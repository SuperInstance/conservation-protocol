use conservation_protocol::*;

fn path(n: usize) -> Vec<Vec<usize>> {
    (0..n)
        .map(|i| (0..n).filter(|&j| j.abs_diff(i) == 1).collect())
        .collect()
}

#[test]
fn rows_reach_every_agent_in_a_long_path() {
    let adj = path(6);
    let mut nodes: Vec<_> = (0..6)
        .map(|i| GossipProtocol::new(format!("a{i}"), i, 6, adj.clone(), 0.1).unwrap())
        .collect();
    for _ in 0..6 {
        let sent: Vec<_> = nodes.iter_mut().map(|n| n.broadcast()).collect();
        for (i, node) in nodes.iter_mut().enumerate() {
            for &j in &adj[i] {
                for m in &sent[j] {
                    node.receive(m).unwrap();
                }
            }
        }
    }
    assert!(nodes.iter().all(|n| n.is_view_complete()));
}

#[test]
fn nan_is_a_violation() {
    let mut d = ViolationDetector::new(1.0, 0.01);
    assert!(d.detect(f64::NAN, 0.0, 0.0, vec![]).is_err());
}

#[test]
fn checksum_covers_the_row() {
    let row = vec![message::SparseEntry { col: 0, value: 1.0 }];
    let mut m = ConservationMessage::new("0", row, 5);
    m.laplacian_row[0].value = 2.0;
    assert!(!m.verify_signature());
}

fn symmetric(n: usize, weight: impl Fn(usize, usize) -> bool) -> Vec<Vec<usize>> {
    (0..n)
        .map(|i| {
            (0..n)
                .filter(|&j| i != j && weight(i.min(j), i.max(j)))
                .collect()
        })
        .collect()
}

#[test]
fn lambda2_matches_published_values() {
    use std::f64::consts::PI;
    for n in [2usize, 5, 9, 20, 60] {
        // Path 2-2cos(pi/n), cycle 2-2cos(2pi/n), complete n (Fiedler 1973).
        let cases = [
            (path(n), 2.0 - 2.0 * (PI / n as f64).cos()),
            (
                symmetric(n, |a, b| b - a == 1 || b - a == n - 1),
                if n == 2 {
                    2.0
                } else {
                    2.0 - 2.0 * (2.0 * PI / n as f64).cos()
                },
            ),
            (symmetric(n, |_, _| true), n as f64),
        ];
        for (adj, want) in cases {
            let got = LaplacianMatrix::from_adjacency(&adj)
                .spectral_gap(0, 0.0)
                .unwrap();
            assert!((got - want).abs() < 1e-9, "n={n}: {got} vs {want}");
        }
    }
    let split = symmetric(8, |a, b| (a < 4) == (b < 4));
    let gap = LaplacianMatrix::from_adjacency(&split).spectral_gap(0, 0.0);
    assert_eq!(gap.unwrap(), 0.0);
}
