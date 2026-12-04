"""Name -> policy object for swarm_wam.evaluate --baseline."""


def make_policy(name, ckpt=None, device="cpu"):
    if name == "orca":
        from swarm_wam.baselines.orca import GeoORCA
        return GeoORCA(prioritized=False)
    if name == "porca":
        from swarm_wam.baselines.orca import GeoORCA
        return GeoORCA(prioritized=True)
    if name == "mapfw":
        from swarm_wam.baselines.mapf_world import MAPFWorldPolicy
        return MAPFWorldPolicy.load(ckpt, device)
    if name == "mappo":
        from swarm_wam.baselines.mappo import MAPPOPolicy
        return MAPPOPolicy.load(ckpt, device)
    if name == "orion":
        from swarm_wam.baselines.orion import ORIONPolicy
        return ORIONPolicy.load(ckpt, device)
    raise ValueError(name)
