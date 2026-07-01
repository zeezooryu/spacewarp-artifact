#!/usr/bin/env python3
import re
import sys

def transform_call_graph(input_dot, output_dot):
    """
    Reads a .dot call-graph file, finds Node0x... -> function mappings, and
    replaces them with the function names while preserving the exact layout.
    """
    # Read all lines
    with open(input_dot, 'r') as f:
        lines = f.readlines()

    # Regex for lines that define a node, e.g.:
    #   Node0x5622d4593370 [shape=record,label="{fputs}"];
    node_def_pattern = re.compile(
        r'^(?P<indent>\s*)(Node0x[0-9a-fA-F]+)\s*\[shape=record,label="\{(?P<func>[^}]+)\}"\];\s*$'
    )

    # Regex for lines that define an edge, e.g.:
    #   Node0x5622d45935a0 -> Node0x5622d4593480;
    edge_pattern = re.compile(
        r'^(?P<indent>\s*)(Node0x[0-9a-fA-F]+)\s*->\s*(Node0x[0-9a-fA-F]+);\s*$'
    )

    # First pass: Build a mapping Node0x... -> function_name
    node_mapping = {}
    for line in lines:
        m = node_def_pattern.match(line)
        if m:
            node_id = m.group(2)
            func_name = m.group('func')
            node_mapping[node_id] = func_name

    # Second pass: Rewrite lines using the node_mapping
    output_lines = []
    for line in lines:
        node_match = node_def_pattern.match(line)
        edge_match = edge_pattern.match(line)

        if node_match:
            # It's a node definition line
            indent, node_id, func_name = node_match.groups()
            # Replace Node0xABC with the actual function name
            # Keep shape=record,label etc. but insert {func_name} in place of Node0x
            new_line = f'{indent}{func_name} [shape=record,label="{{{func_name}}}"];\n'
            output_lines.append(new_line)

        elif edge_match:
            # It's an edge definition line
            indent, src_id, dst_id = edge_match.groups()
            src_func = node_mapping.get(src_id, src_id)  # Fallback if not found
            dst_func = node_mapping.get(dst_id, dst_id)
            new_line = f'{indent}{src_func} -> {dst_func};\n'
            output_lines.append(new_line)

        else:
            # For all other lines, leave them exactly as-is
            output_lines.append(line)

    # Write out the transformed file
    with open(output_dot, 'w') as f:
        f.writelines(output_lines)

    print(f"Transformed file saved to {output_dot}")


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <input.dot> <output.dot>")
        sys.exit(1)

    input_file = sys.argv[1]
    output_file = sys.argv[2]
    transform_call_graph(input_file, output_file)
