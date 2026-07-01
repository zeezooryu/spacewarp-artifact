import networkx as nx
from networkx.readwrite import json_graph
import json
import sys
import argparse

# Set up argument parsing
# Example usage: python simple_dot_to_json_converter.py input.dot output.json
parser = argparse.ArgumentParser(description='Convert DOT file to JSON graph format')
parser.add_argument('input_file', help='Path to the input DOT file')
parser.add_argument('output_file', help='Path for the output JSON file')
args = parser.parse_args()

# Use command line arguments for file paths
dot_file_path = args.input_file
output_file_path = args.output_file

# Read the DOT file
G = nx.drawing.nx_pydot.read_dot(dot_file_path)

print("Number of nodes:", G.number_of_nodes())
print("Number of edges:", G.number_of_edges())

# Write JSON output.
# Use edges="links" so the output matches the legacy benchmark format that
# every llama3_agent_*.py reads via json_graph.node_link_graph(data, edges="links").
# networkx >= 3.0 defaults to edges="edges" which would silently leave the
# agent-side graph empty.
with open(output_file_path, 'w') as outfile:
    data = json_graph.node_link_data(G, edges="links")
    json.dump(data, outfile, indent=4)

print(f"Graph converted and saved to {output_file_path}")
