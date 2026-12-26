//! Gossip protocol for broadcasting Laplacian rows.

use crate::consensus::ConsensusTracker;
use crate::laplacian::LaplacianMatrix;
use crate::message::ConservationMessage;
use thiserror::Error;

/// Errors for gossip operations.
#[derive(Error, Debug, Clone, PartialEq)]
pub enum GossipError {
    #[error("agent {agent} not found in network")]
    AgentNotFound { agent: String },
    #[error("network size mismatch")]
    NetworkSizeMismatch,
    #[error("invalid network: {0}")]
    InvalidNetwork(String),
    #[error("row of agent {agent} is not a Laplacian row")]
    BadRow { agent: String },
    #[error("laplacian error: {0}")]
    Laplacian(#[from] crate::laplacian::LaplacianError),
}

/// A gossip round result.
#[derive(Debug, Clone, PartialEq)]
pub struct GossipRoundResult {
    /// Number of rows updated in this round.
    pub rows_updated: usize,
    /// Whether the whole network is known and λ₂ reaches the threshold.
    pub converged: bool,
    /// λ₂ of the network, or `None` while some row is unknown or the rows
    /// disagree with each other.
    pub spectral_gap: Option<f64>,
}

/// The gossip protocol engine.
#[derive(Debug, Clone)]
pub struct GossipProtocol {
    /// Agent id for this node.
    agent_id: String,
    /// Agent index in the network.
    agent_index: usize,
    /// Network size.
    n: usize,
    /// Local view of the global Laplacian.
    laplacian: LaplacianMatrix,
    /// Adjacency list (who we talk to).
    adjacency: Vec<Vec<usize>>,
    /// Consensus tracker.
    consensus: ConsensusTracker,
    /// Timestamp of the row held for each agent; 0 means not known.
    stamps: Vec<u64>,
    /// Monotonic clock for timestamps.
    clock: u64,
}

impl GossipProtocol {
    /// Create a new gossip protocol node.
    ///
    /// `adjacency` must list `n` agents (at most 512), with every link given
    /// from both ends and no self-links or repeats.
    pub fn new(
        agent_id: impl Into<String>,
        agent_index: usize,
        n: usize,
        adjacency: Vec<Vec<usize>>,
        spectral_threshold: f64,
    ) -> Result<Self, GossipError> {
        let bad = |why: &str| GossipError::InvalidNetwork(why.into());
        if adjacency.len() != n || agent_index >= n {
            return Err(GossipError::NetworkSizeMismatch);
        }
        if n > crate::laplacian::MAX_NODES {
            return Err(bad("too many agents"));
        }
        if !spectral_threshold.is_finite() {
            return Err(bad("threshold is not finite"));
        }
        let full = LaplacianMatrix::from_adjacency(&adjacency);
        full.eigenvalues()?;

        // Only our own row is known at first.
        let mut laplacian = LaplacianMatrix::zeros(n);
        laplacian.rows[agent_index] = full.rows[agent_index].clone();
        let mut stamps = vec![0; n];
        stamps[agent_index] = 1;
        Ok(Self {
            agent_id: agent_id.into(),
            agent_index,
            n,
            laplacian,
            adjacency,
            consensus: ConsensusTracker::new(spectral_threshold),
            stamps,
            clock: 1,
        })
    }

    /// Get the agent id.
    pub fn agent_id(&self) -> &str {
        &self.agent_id
    }

    /// Get the network size.
    pub fn network_size(&self) -> usize {
        self.n
    }

    /// Get a reference to the local Laplacian.
    pub fn laplacian(&self) -> &LaplacianMatrix {
        &self.laplacian
    }

    /// Get a mutable reference to the local Laplacian.
    pub fn laplacian_mut(&mut self) -> &mut LaplacianMatrix {
        &mut self.laplacian
    }

    /// The messages to send to every neighbor: one per row we know, our own
    /// and the ones passed on to us, so that rows cross the whole network.
    pub fn broadcast(&mut self) -> Vec<ConservationMessage> {
        self.clock = self.clock.saturating_add(1);
        self.stamps[self.agent_index] = self.clock;
        self.laplacian
            .rows
            .iter()
            .zip(&self.stamps)
            .enumerate()
            .filter(|(_, (_, &stamp))| stamp > 0)
            .map(|(i, (row, &stamp))| ConservationMessage::new(i.to_string(), row.clone(), stamp))
            .collect()
    }

    /// Receive and merge one message.
    ///
    /// Returns `Ok(false)` if nothing changed: a failed checksum, a row no
    /// newer than the one held, or news about our own row.
    pub fn receive(&mut self, msg: &ConservationMessage) -> Result<bool, GossipError> {
        if msg.validate().is_err() {
            return Ok(false);
        }
        let bad = || GossipError::BadRow {
            agent: msg.sender_id.clone(),
        };
        let from: usize = msg.sender_id.parse().map_err(|_| bad())?;
        if from >= self.n {
            return Err(GossipError::AgentNotFound {
                agent: msg.sender_id.clone(),
            });
        }
        let row = &msg.laplacian_row;
        let sum: f64 = row.iter().map(|e| e.value).sum();
        let scale: f64 = row.iter().map(|e| e.value.abs()).sum();
        if row
            .iter()
            .any(|e| e.col >= self.n || (e.col != from && e.value > 0.0))
            || sum.abs() > 1e-9 * scale.max(1.0)
        {
            return Err(bad());
        }
        if from == self.agent_index || msg.timestamp <= self.stamps[from] {
            return Ok(false);
        }
        let changed = self.stamps[from] == 0 || self.laplacian.rows.get(from) != Some(row);
        self.laplacian.set_row(from, row.clone())?;
        self.stamps[from] = msg.timestamp;
        Ok(changed)
    }

    /// One synchronous round: take the messages of each neighbor, then check
    /// the network. `receive_fn(i)` returns what neighbor `i` broadcast.
    pub fn gossip_round<F>(&mut self, receive_fn: F) -> Result<GossipRoundResult, GossipError>
    where
        F: Fn(usize) -> Vec<ConservationMessage>,
    {
        let neighbors = self.adjacency[self.agent_index].clone();
        let mut updated = 0;
        for msg in neighbors.iter().flat_map(|&i| receive_fn(i)) {
            if self.receive(&msg)? {
                updated += 1;
            }
        }
        let spectral_gap = self.view_gap();
        let converged = self
            .consensus
            .check_convergence(spectral_gap.unwrap_or(f64::NAN));
        Ok(GossipRoundResult {
            rows_updated: updated,
            converged,
            spectral_gap,
        })
    }

    fn view_gap(&self) -> Option<f64> {
        if !self.is_view_complete() {
            return None;
        }
        self.laplacian.spectral_gap(0, 0.0).ok()
    }

    /// Check if the local Laplacian view is complete (all rows filled).
    pub fn is_view_complete(&self) -> bool {
        self.stamps.iter().all(|&s| s > 0)
    }

    /// Get the current consensus state.
    pub fn consensus_state(&self) -> &crate::consensus::ConsensusState {
        self.consensus.state()
    }

    /// The last λ₂ reading: NaN if the network was not fully known then.
    pub fn current_spectral_gap(&self) -> f64 {
        self.consensus.current_spectral_gap()
    }

    /// Run gossip rounds until the check passes or `max_rounds` is reached.
    pub fn run_until_convergence<F>(
        &mut self,
        max_rounds: usize,
        receive_fn: F,
    ) -> Result<GossipRoundResult, GossipError>
    where
        F: Fn(usize, usize) -> Vec<ConservationMessage>,
    {
        for round in 0..max_rounds {
            let result = self.gossip_round(|i| receive_fn(round, i))?;
            if result.converged {
                return Ok(result);
            }
        }
        Ok(GossipRoundResult {
            rows_updated: 0,
            converged: false,
            spectral_gap: self.view_gap(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::SparseEntry;

    #[test]
    fn test_new_protocol() {
        let adjacency = vec![vec![1], vec![0, 2], vec![1]];
        let proto = GossipProtocol::new("agent-0", 0, 3, adjacency, 0.5).unwrap();
        assert_eq!(proto.agent_id(), "agent-0");
        assert_eq!(proto.network_size(), 3);
    }

    #[test]
    fn test_broadcast() {
        let adjacency = vec![vec![1], vec![0]];
        let mut proto = GossipProtocol::new("agent-0", 0, 2, adjacency, 0.5).unwrap();
        let msgs = proto.broadcast();
        assert_eq!(msgs.len(), 1); // one neighbor
        assert_eq!(msgs[0].sender_id, "0");
    }

    #[test]
    fn test_receive_valid_message() {
        let adjacency = vec![vec![1], vec![0]];
        let mut proto = GossipProtocol::new("agent-0", 0, 2, adjacency, 0.5).unwrap();

        let msg = ConservationMessage::new(
            "1",
            vec![
                SparseEntry {
                    col: 0,
                    value: -1.0,
                },
                SparseEntry { col: 1, value: 1.0 },
            ],
            1,
        );
        let result = proto.receive(&msg).unwrap();
        assert!(result);
    }

    #[test]
    fn test_receive_tampered_message() {
        let adjacency = vec![vec![1], vec![0]];
        let mut proto = GossipProtocol::new("agent-0", 0, 2, adjacency, 0.5).unwrap();

        let mut msg = ConservationMessage::new("1", vec![], 1);
        msg.signature = "tampered".into();
        let result = proto.receive(&msg).unwrap();
        assert!(!result);
    }

    #[test]
    fn test_is_view_complete() {
        let adjacency = vec![vec![1], vec![0]];
        let mut proto = GossipProtocol::new("agent-0", 0, 2, adjacency, 0.5).unwrap();
        // Our own row is set, but the other agent's row is not.
        assert!(!proto.is_view_complete());

        // Receive the other agent's row.
        let msg = ConservationMessage::new(
            "1",
            vec![
                SparseEntry {
                    col: 0,
                    value: -1.0,
                },
                SparseEntry { col: 1, value: 1.0 },
            ],
            1,
        );
        proto.receive(&msg).unwrap();
        assert!(proto.is_view_complete());
    }

    #[test]
    fn test_convergence_detection() {
        // Complete graph converges fast.
        let adjacency = vec![vec![1, 2], vec![0, 2], vec![0, 1]];
        let mut proto = GossipProtocol::new("agent-0", 0, 3, adjacency, 0.1).unwrap();

        // Fill all rows to simulate a complete view.
        let msg1 = ConservationMessage::new(
            "1",
            vec![
                SparseEntry {
                    col: 0,
                    value: -1.0,
                },
                SparseEntry { col: 1, value: 2.0 },
                SparseEntry {
                    col: 2,
                    value: -1.0,
                },
            ],
            1,
        );
        let msg2 = ConservationMessage::new(
            "2",
            vec![
                SparseEntry {
                    col: 0,
                    value: -1.0,
                },
                SparseEntry {
                    col: 1,
                    value: -1.0,
                },
                SparseEntry { col: 2, value: 2.0 },
            ],
            1,
        );
        proto.receive(&msg1).unwrap();
        proto.receive(&msg2).unwrap();

        // Compute spectral gap directly from the laplacian.
        let gap = proto.laplacian().spectral_gap(200, 1e-10).unwrap();
        // For K3, λ₂ = 3.0, which should exceed threshold 0.1.
        assert!(
            gap > 0.1,
            "spectral gap should be positive for complete graph, got {gap}"
        );
    }

    #[test]
    fn test_consensus_state_initially_awaiting() {
        let adjacency = vec![vec![1], vec![0]];
        let proto = GossipProtocol::new("agent-0", 0, 2, adjacency, 0.5).unwrap();
        assert_eq!(
            *proto.consensus_state(),
            crate::consensus::ConsensusState::Awaiting
        );
    }
}
