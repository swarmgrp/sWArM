"""Matched baselines for the sWArM benchmark (journal comparison, 25 Nov 2026).

Every baseline is a policy object with reset(ep) / command(ep, tick) -> body twists [N, 3], run by the same
swarm_sim.episode.Episode on the same seeds, dynamics, collision accounting, success test and time limits as
sWArM. Information available to a robot (identical for every method, see common.py):
  own pose (odometry), own sensors, the static occupancy map, the robot's own goal for the current stage (the same
  world goal from which sWArM's anchor and route hint are computed; none for followers), the instruction (which
  names the leader for follow), and radio messages from the K <= 6 nearest teammates within 5 m with a one-tick
  delay. Nothing else of the mission or of the teammates is read.

  orca.py        geodesic + ORCA, prioritized geodesic + ORCA                (no learning)
  mapf_world.py  MAPF-World (Yang et al. 2025) adapted to continuous kinematics
  graph_actor.py decentralized graph actor used by graph MAPPO
  mappo.py       graph MAPPO, shared GNN actor + centralized critic, same simulator-step budget
  orion.py       ORION (Zhang et al. 2026) adapted: option-critic over a free-space waypoint graph
"""
