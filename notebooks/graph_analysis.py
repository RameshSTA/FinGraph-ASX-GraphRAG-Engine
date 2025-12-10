# Save this as notebooks/graph_analysis.py
import os
import sys
import networkx as nx
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from neo4j import GraphDatabase

# Setup
load_dotenv()
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

def visualize_graph():
    print("🔬 Starting Graph Exploratory Data Analysis (EDA)...")
    
    # 1. Fetch Relationships from Neo4j
    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI"), 
        auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
    )
    
    query = """
    MATCH (n)-[r]->(m)
    RETURN n.id AS source, type(r) AS edge, m.id AS target
    LIMIT 50
    """
    
    G = nx.DiGraph()
    
    with driver.session() as session:
        results = session.run(query)
        for record in results:
            # We truncate IDs for cleaner visualization
            source = str(record['source'])[:8]
            target = str(record['target'])[:8]
            edge = record['edge']
            G.add_edge(source, target, label=edge)
            
    driver.close()
    
    print(f"   Found {G.number_of_nodes()} Nodes and {G.number_of_edges()} Edges.")
    
    if G.number_of_nodes() == 0:
        print("   ⚠️ Graph is empty. Did you run ingestion?")
        return

    # 2. Visualize using NetworkX
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G, seed=42)
    
    # Draw Nodes
    nx.draw_networkx_nodes(G, pos, node_size=700, node_color='lightblue')
    
    # Draw Edges
    nx.draw_networkx_edges(G, pos, width=2, alpha=0.5, edge_color='gray')
    
    # Draw Labels
    nx.draw_networkx_labels(G, pos, font_size=10, font_family="sans-serif")
    edge_labels = nx.get_edge_attributes(G, 'label')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)
    
    plt.title("Knowledge Graph Sample (First 50 Relationships)")
    output_path = "./data/processed/graph_viz.png"
    plt.savefig(output_path)
    print(f"✅ Visualization saved to {output_path}")

if __name__ == "__main__":
    visualize_graph()