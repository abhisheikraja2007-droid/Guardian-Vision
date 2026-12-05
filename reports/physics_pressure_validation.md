# Simulated Physical Crush Validation

**Status:** **`PASS`** (Simulation-based physical consistency; not real-world pressure calibration)  
**Simulator:** `pysocialforce==1.1.2` (`ObstacleForce.get_force()` wall-repulsion norm)  
**Independent Windows:** `16` non-overlapping 10-step windows across 4 bottleneck densities  
**Pearson Correlation `r(R_crush, F_wall)`:** **`0.5782`** (95% bootstrap CI: `[0.2110, 0.8875]`)  

## Scenario Breakdown

| Scenario | Agents | Mean `R_crush` Proxy | Mean `F_wall` (`ObstacleForce`) |
|---|---:|---:|---:|
| `low_density` | `15` | `9.453` | `11.2776` |
| `increasing_density` | `35` | `21.4569` | `42.7954` |
| `bottleneck_compression` | `60` | `31.31` | `76.2588` |
| `high_surge` | `85` | `42.9065` | `111.2606` |

## Limitations
- `pysocialforce` is a 2D social-force particle simulator; `ObstacleForce` is exponential wall repulsion, not calibrated physical crowd pressure (kPa/N/m).
