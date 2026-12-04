# sWArM: Geodesic-Guided World-Action Modeling for Decentralized Multi-Robot Coordination

sWArM coordinates teams of 5-10 **simple** wheeled robots on six coordination tasks: formation, gather, follow, swap, patrol and sequence.

- **Robots:** discs of 0.36 m with differential or holonomic drive.
- **What each robot sees:** its own 64×48 RGB camera, a 16-beam range ring, its odometry, a template instruction, and the plans broadcast by at most six teammates within 5 m.
- **Model:** one 2.76 M-parameter flow-matching transformer, shared by every robot and run independently on each one. It generates the robot's next 2 s of commands together with the next 2 s of motion of itself and its neighbours.
- **Message:** the kinematic rollout of the chunk the robot is about to execute (where it will be at 0.5, 1 and 2 s), plus its phase. It is about 22 bytes and can be checked against what the sender does next.

The paper is in [`paper/main.pdf`](paper/main.pdf).

<p align="center"><img src="docs/media/demo_formation.gif" width="760" alt="sWArM, formation with ten robots in the supermarket"></p>
<p align="center"><sub>Final model, test episode (seed 9500147): "form a wedge next to the blue deposit", ten robots, supermarket. Left: what each robot's network receives from its 64×48 camera. Right: top-down view with 3 s trails and goals (x). Sped up.</sub></p>

## Videos

The six tasks with the final model, on the test episodes drawn in the paper (sped up):

| formation (N=10) | gather (N=10) | swap (N=10) |
|:---:|:---:|:---:|
| <img src="docs/media/formation.gif" width="260"> | <img src="docs/media/gather.gif" width="260"> | <img src="docs/media/swap.gif" width="260"> |
| **patrol (N=10)** | **sequence (N=10)** | **follow (N=8)** |
| <img src="docs/media/patrol.gif" width="260"> | <img src="docs/media/sequence.gif" width="260"> | <img src="docs/media/follow.gif" width="260"> |

- **Full video:** [`paper/sWArM_deployment.mp4`](paper/sWArM_deployment.mp4) (1080p, 3.5 min) shows the six episodes at 3× real time, together with each robot's camera. It was produced by `scripts/paper_video.py`.

## Results

The test set comprises 1,200 closed-loop episodes: 6 tasks × \(N \in \{5,6,8,10\}\) × 50 seeds, none of which were used for training or model selection. All methods are evaluated under identical conditions and on paired seeds, using exact McNemar tests and Wilson confidence intervals.

| Method | Success | Paired result against sWArM |
|---|---:|---|
| Prioritized geodesic ORCA (hand-designed protocol) | 84.8% | Tie (p = 0.94), collision-free |
| **sWArM** | **84.6%** | — |
| ORION (adapted) | 76.2% | Worse |
| Geodesic ORCA | 73.5% | Worse |
| Graph MAPPO | 31.8% | Worse |
| MAPF-World (adapted) | 9.6% | Worse |

sWArM outperforms all learning-based and adapted baselines and matches prioritized geodesic ORCA, a hand-designed protocol that remains collision-free. The paired comparison shows that sWArM significantly outperforms ORION, geodesic ORCA, Graph MAPPO, and MAPF-World. sWArM scales better with the team size than prioritized ORCA (81% vs. 74% at \(N=10\), p = 0.008) and achieves better performance on patrol (99% vs. 79%) and sequence tasks (74% vs. 65%).

## Data

The final model was trained on 9,882 episodes: 7,882 expert episodes. Episodes are stored as **states only**. Images are re-rendered on demand by the simulator's GPU ray caster. The dataset is on Hugging Face as a **private** repo for now, `RivaDNeira/sWArM`; ask for access. Seeds:
- expert data: 1,000,000+;
- correction round R: (R+1)·10⁶+;
- validation: 9.0·10⁶+;
- test: 9.5·10⁶+.

## Layout

```
swarm_sim/core.py          simulator: kinematics, collisions (contact onsets), ray-cast camera 64x48 + 16-beam ring
swarm_sim/worlds.py        maps -> occupancy grid, free-space sampling, deposits, geodesic distance fields (C Dijkstra)
swarm_sim/maps/            vector maps of the 8 SWARM worlds (<world>_vector.yaml)
swarm_sim/tasks.py         the six tasks for N robots: missions, anchors, instructions, phases, assignment-free success
swarm_sim/expert.py        centralized expert: slot assignment, geodesic fields, sampling RVO (ORCA-style) with
                           priorities, deadlock breaker, make-way rule, follow pursuit, diff/omni drive conversion
swarm_sim/episode.py       episode specs (replayable), 15 Hz loop with expert / policy / DAgger mux, state-only npz
swarm_sim/render_torch.py  batched GPU renderer (equivalent to the NumPy one)
swarm_sim/gen_data.py      expert data and DAgger rounds (sharded, resumable)
swarm_sim/baselines.py     kinematic forecasters (constant twist, chunk rollout)
swarm_wam/model.py         sWArM model (policy / dynamics / joint queries, risk heads, ablation flags)
swarm_wam/data.py          samples: messages from executed rollouts with delay/noise/drop, residual futures, risks
swarm_wam/route.py         route hint from the static map
swarm_wam/train.py         training (bf16, AdamW, curriculum in N, task balance, ablations)
swarm_wam/policy.py        closed-loop controller (message bus, replanning) + DAgger mux
swarm_wam/evaluate.py      closed-loop val/test sets (paired seeds), McNemar + Wilson comparison
swarm_wam/baselines/       baselines of the paper (geodesic / prioritized ORCA, graph MAPPO, ORION, MAPF-World)
scripts/plan.sh            the execution plan, one stage per call, in an ephemeral container with a CPU cap
scripts/paper_*.py         figures, numbers and video of the paper
tests/                     model, renderer equivalence, pipeline, expert gate, simulator benchmark
results/                   expert gates, capacity and model checks
docs/media/                videos (GIF) shown in this README
paper/                     PDF, figures and deployment video
```

## Running

The code runs in the LeRobot 0.7 Python environment (PyTorch + CUDA). The development container is `swarmbots/jazzy-harmonic`, where that environment lives at `/opt/lerobot`.

```bash
/opt/lerobot/bin/python -m tests.test_model          # model checks (CPU)
OMP_NUM_THREADS=1 /opt/lerobot/bin/python -m tests.bench_sim   # simulator speed on one core
./scripts/plan.sh <stage>                            # check, data, bc, offline, ablations, val, dagger R, test, report
```

## Maps

The 8 world maps (`swarm_sim/maps`) are 2-D vector outlines derived from the geometry of the SWARM Gazebo worlds. Four of those worlds are original. The other four are adapted from third-party assets:
- `electrical_substation` and `rubber_factory`: Robotnik `robotnik_gazebo_worlds`, BSD;
- `colored_warehouse`: Gazebo Fuel `hboc/simple_colored_warehouse`, CC BY 4.0;
- `tugbot_warehouse`: the MOV.AI Warehouse model, CC BY-NC-ND 4.0.

The maps contain only wall and obstacle outlines. sWArM-Sim renders its own flat-coloured images, so no third-party mesh or texture is used or redistributed. 
