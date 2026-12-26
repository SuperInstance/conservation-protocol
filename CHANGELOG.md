# Changelog

## 0.2.0

- Agents now pass on the rows they hear, so a view can cover the whole network.
- No λ₂ and no convergence while the view is incomplete or inconsistent. Eigenvalues use Jacobi for every size up to 512 nodes.
- NaN is a conservation violation. Negative eigenvalues are computed, not guessed from the diagonal.
- The message checksum covers the row.
- API: `GossipProtocol::new`, `ConservationMessage::from_adjacency`, `full_check` and `detect_negative_eigenvalues` return `Result`; `gossip_round` takes a list of messages per neighbor; `spectral_gap` is an `Option`.

All notable changes will be documented here.
## [0.1.0] - 2026-06-08
### Added
- Initial release
