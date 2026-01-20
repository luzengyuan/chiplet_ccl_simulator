import json
from typing import Dict, List, Union


class Program:
    def __init__(self, op: str, op_param: Dict[str, int]):
        self.op = op
        self.op_param = op_param

    def __repr__(self):
        return f"Program(op={self.op}, op_param={self.op_param})"


ProgramKey = Union[int, str]  # int core_id, or special lanes like "interface"


def load_command_stream(json_path: str) -> Dict[ProgramKey, List[Program]]:
    """
    Load command_stream.json and return:
      { core_id : [Program, Program, ...] }
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    cores_program: Dict[ProgramKey, List[Program]] = {}

    for core_id_str, ops in data["cores"].items():
        # Support numeric core IDs plus special lanes like "interface"
        key: ProgramKey = int(core_id_str) if str(core_id_str).isdigit() else str(core_id_str)
        cores_program[key] = []

        for entry in ops:
            op = entry["op"]

            # op_param = all fields except "op"
            op_param = {
                k: v for k, v in entry.items()
                if k != "op"
            }

            program = Program(op=op, op_param=op_param)
            cores_program[key].append(program)

    return cores_program


# Example usage
if __name__ == "__main__":
    programs = load_command_stream("command_stream.json")

    for core_id, prog_list in programs.items():
        print(f"\nCore {core_id}:")
        for p in prog_list:
            print(" ", p)
