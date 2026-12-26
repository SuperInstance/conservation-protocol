# conservation-protocol

Agent communication via Laplacian gossip — the network topology IS the message.

## The Problem

Multi-agent systems need consensus. The standard approaches — Raft, Paxos, Byzantine agreement — all treat the network as a transparent transport layer. The agents send opaque payloads and vote on proposals. But the *structure* of the network already encodes consensus information. A fully connected graph reaches consensus faster than a sparse one. A graph with a bottleneck (small spectral gap) converges slowly. Why not make the network topology itself the communication primitive?

## The Insight

The graph Laplacian matrix L has a deep spectral property: its second-smallest eigenvalue λ₂ (algebraic connectivity) measures how well-connected the graph is. For a connected graph, λ₂ > 0. For a disconnected graph, λ₂ = 0. λ₂ is the spectral gap.

If each agent knows its own row of L (its local connections), and agents gossip rows to each other, every agent eventually reconstructs the full Laplacian. Once they have it, they compute λ₂. If λ₂ exceeds a threshold, the network has reached structural consensus — not about *what* to agree on, but about *whether the network itself is cohesive enough to trust*.

The Laplacian's row sums are always zero and every connection is bidirectional. Separately, `ViolationDetector` checks that two numbers you supply, γ and η, add up to a constant C.

## How It Works

### Message Format

Each `ConservationMessage` carries one agent's sparse Laplacian row in CSR format:

```text
Agent 1 (connected to agents 0 and 2):
  laplacian_row = [SparseEntry(0, -1.0), SparseEntry(1, 2.0), SparseEntry(2, -1.0)]
```

The diagonal entry is the degree (number of connections). Off-diagonal entries are -1 for each neighbor. Row sums are always zero.

The `signature` field is an unkeyed FNV-1a checksum of sender, row and timestamp. It catches accidental damage. It does not authenticate anyone.

### Laplacian Matrix

The `LaplacianMatrix` stores rows in sparse CSR format. It provides:
- `from_adjacency()` — build from an adjacency list
- `multiply()` — sparse matrix-vector product
- `eigenvalues()`, `power_iteration()` and `algebraic_connectivity()` (λ₂) — all by the cyclic Jacobi method, for symmetric matrices of up to 512 nodes

### Gossip Protocol

`GossipProtocol` manages the local agent state:

1. **Initialize**: Agent constructs its own Laplacian row from the adjacency list
2. **Broadcast**: Send every row you know to all neighbors, so rows are passed on
3. **Receive**: Merge incoming rows into the local Laplacian
4. **Check**: Once every row is known, compute λ₂ and update the state. Until then there is no λ₂
5. **Repeat** until converged or max rounds hit

The `gossip_round()` method does receive and check in one step; call `broadcast()` for what to send. A path of n agents needs n − 2 rounds before the ends know every row.

### Consensus State Machine

```text
Awaiting → Converging → Reached → Lost
   ↑          ↑                     │
   └──────────┴─────────────────────┘
```

- **Awaiting**: the network is not fully known, or λ₂ = 0
- **Converging**: λ₂ > 0 but below threshold
- **Reached**: λ₂ ≥ threshold
- **Lost**: λ₂ dropped after reaching threshold (agent left or data corrupted)

The tracker maintains a full history of spectral gap values, enabling monotonicity checks and convergence rate estimation.

### Violation Detection

The `ViolationDetector` checks two invariants:

1. **Conservation**: γ + η must equal C within tolerance. Violations are corrected by proportional adjustment (harmonic correction — distribute the deviation across γ and η proportional to their magnitudes).
2. **Positive semidefiniteness**: A proper Laplacian has no negative eigenvalues; the detector computes them.

## Code

```rust
use conservation_protocol::GossipProtocol;

// 3-agent line: 0 — 1 — 2
let adjacency = vec![vec![1], vec![0, 2], vec![1]];
let mut nodes: Vec<_> = (0..3)
    .map(|i| GossipProtocol::new(format!("agent-{i}"), i, 3, adjacency.clone(), 0.5).unwrap())
    .collect();

let sent: Vec<_> = nodes.iter_mut().map(|n| n.broadcast()).collect();
let middle = nodes[1].gossip_round(|i| sent[i].clone()).unwrap();
assert!(middle.converged);
println!("Spectral gap: {:.3}", middle.spectral_gap.unwrap()); // 1.000
```

```rust
use conservation_protocol::{LaplacianMatrix, ViolationDetector};

let laplacian = LaplacianMatrix::from_adjacency(&[vec![1], vec![0]]);
let mut detector = ViolationDetector::new(10.0, 0.01);

// Check γ + η = C
let report = detector
    .full_check(6.0, 3.0, &laplacian, vec!["agent-0".into()], 100)
    .unwrap();
assert!(report.has_violations());
println!("Corrected: γ={}, η={}", report.corrected_gamma, report.corrected_eta);
```

## Module Map

| Module | Responsibility | Key Types |
|---|---|---|
| `message` | Sparse Laplacian row messages with FNV signatures | `ConservationMessage`, `SparseEntry` |
| `laplacian` | Sparse CSR matrix, Jacobi eigenvalues, spectral gap | `LaplacianMatrix` |
| `gossip` | Row broadcast, merge, convergence rounds | `GossipProtocol`, `GossipRoundResult` |
| `consensus` | λ₂ threshold state machine with history | `ConsensusTracker`, `ConsensusState` |
| `violation` | Conservation (γ+η=C) detection, harmonic correction | `ViolationDetector`, `ViolationReport` |

## Design Decisions

**Why Laplacian rows and not eigenvectors?** A Laplacian row is a *local* computation — each agent only needs to know its neighbors. Eigenvectors are *global* and require the full matrix. By gossiping rows, agents progressively reconstruct the global structure without any single agent ever needing the full picture at once.

**Why Jacobi?** It is short, accurate and returns every eigenvalue. It costs O(n³), so networks are limited to 512 nodes.

**Why no external math libraries?** `nalgebra` and `ndarray` are excellent but bring in hundreds of dependencies for what amounts to a 50-line sparse matvec, a 40-line Jacobi sweep, and nothing else. For small agent networks the hand-rolled code is quick to compile and easy to read.

**Why an FNV-1a checksum instead of HMAC?** This crate is designed for deterministic simulations and testing on a trusted network. If you need authentication, wrap `ConservationMessage` in your own authenticated channel.

**Why the `Awaiting → Converging → Reached → Lost` state machine?** Binary consensus (reached / not reached) loses the trajectory information. The four states capture the *path* to consensus: you can monitor convergence rate, detect stalls, and react to topology changes (agents joining/leaving cause `Lost`). The `rounds_in_state` counter lets you set timeouts per phase.

## Stats

- Pure Rust, zero unsafe
- No external math libraries
- Dependencies: `serde`, `serde_json`, `thiserror`

## License

MIT
