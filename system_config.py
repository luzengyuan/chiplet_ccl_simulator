import json
from typing import Dict, Any


class SysConfig:
    def __init__(
        self,
        num_cores: int,
        frequency: Dict[str, Any],
        memory: Dict[str, Any],
        compute: Dict[str, Any],
    ):
        self.num_cores = num_cores

        # Frequency
        self.default_ghz = frequency.get("default_ghz")
        self.per_core_ghz = {
            int(core_id): ghz
            for core_id, ghz in frequency.get("per_core_ghz", {}).items()
        }

        # Memory latency parameters
        self.load_base = memory.get("load_base")
        self.load_per_line = memory.get("load_per_line")
        self.store_base = memory.get("store_base")
        self.store_per_line = memory.get("store_per_line")
        self.queue_penalty = memory.get("queue_penalty")

        # Compute parameters
        self.compute_per_tile = compute.get("per_tile")

    @classmethod
    def from_json(cls, json_path: str) -> "SysConfig":
        with open(json_path, "r") as f:
            data = json.load(f)

        return cls(
            num_cores=data["num_cores"],
            frequency=data["frequency"],
            memory=data["memory"],
            compute=data["compute"],
        )

    def get_core_freq(self, core_id: int) -> float:
        """Return per-core frequency if specified, else default."""
        return self.per_core_ghz.get(core_id, self.default_ghz)

    def __repr__(self):
        return (
            f"SysConfig(num_cores={self.num_cores}, "
            f"default_ghz={self.default_ghz}, "
            f"per_core_ghz={self.per_core_ghz})"
        )


# Example usage
if __name__ == "__main__":
    sys_cfg = SysConfig.from_json("system_config.json")

    print(sys_cfg)
    for cid in range(sys_cfg.num_cores):
        print(f"Core {cid} frequency: {sys_cfg.get_core_freq(cid)} GHz")
