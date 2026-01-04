import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizer
import json
import math
import numpy as np
import networkx as nx
import torch
import torch.nn.functional as F
import itertools
from scipy.stats import chi2
import time
from collections import defaultdict
from itertools import product
import networkx as nx
import json
from itertools import product


def analyze_sequences(file_path, context_file="context_dict.json", distance =7):
    pair_counts = defaultdict(int)         # (x, y) -> count of sequences
    context_counts = defaultdict(lambda: defaultdict(int))  # (x, y) -> {z -> count}

    with open(file_path, 'r') as f: 
        for line in f: 
            print(line)
            seen_pairs = set()
            # Parse sequence of integers 
            seq = [int(x) for x in line.strip().split() if x.strip()] 
            # For each ordered pair (x, y) where y occurs after x 
            for i in range(len(seq)): 
                for j in range(i + 1, min(len(seq),distance)): 
                    x, y = seq[i], seq[j]         
                    if x == y or (x, y) in edge_probs:
                        continue  # skip self-loop or already computed edges

                    pair = (x, y)
                    if pair not in seen_pairs:
                        pair_counts[pair] += 1
                    seen_pairs.add(pair)
                
                    # Find elements that appear before x (so before both x and y)
                    before_xy = set(seq[:i])
                    for z in before_xy:
                        context_counts[pair][z] += 1

    
    # 🔹 Post-processing: ensure context sums match pair counts
    ratio_context = {}
    for pair, z_counts in context_counts.items():
        total_context_sum = sum(z_counts.values())
        total_pairs = pair_counts[pair]
        if total_context_sum < total_pairs:
            z_counts[0] = total_pairs - total_context_sum
        ratio_context[pair] = {
            z: round(count / total_pairs, 3) for z, count in z_counts.items()
        }


    context_dict_json = {
        str(pair): list(z_counts.items()) for pair, z_counts in ratio_context.items()
    }
    with open(context_file, "w") as f:
        json.dump(context_dict_json, f, indent=2)

    #print(f"✅ Results written to:\n  {pair_file}\n  {context_file}")
    return ratio_context

def compute_marginal_probabilities(file_path, outputfile = "marginalprobs.json"):
    """
    Computes p(x) for each number x appearing in sequences.
    p(x) = (# of sequences containing x) / (total number of sequences)

    Args:
        file_path (str): path to the text file, one sequence per line, numbers separated by space or comma.

    Returns:
        dict: {x: p(x)}
    """
    counts = defaultdict(int)
    total_sequences = 0

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # split by space or comma
            tokens = line.replace(',', ' ').split()
            # use a set to count each number only once per sequence
            unique_numbers = set(tokens)
            for num in unique_numbers:
                counts[num] += 1
            total_sequences += 1

    # compute probabilities
    p_x = {num: count / total_sequences for num, count in counts.items()}
    
    # save to JSON
    with open(outputfile, "w") as f:
        json.dump(p_x, f, indent=4)
    print(f"📁 Marginal probabilities saved to: {outputfile}")

    return p_x

# Example usage:
# p_x = compute_marginal_probabilities("sequences.txt")
# print(p_x)

def compute_token_prob_n_steps(model, tokenizer, input_ids, target_id, edge_probs, n=7, prob_thresh=0.01, device=None): 
    """ Explore top-k next tokens up to n levels deep and return probabilities of all distinct paths that end with target_id. 
    If edge_probs already contains the probability for this (x, y) pair, it returns it directly without recomputation. Parameters: 
    model : trained language model tokenizer : its tokenizer input_ids : list of token IDs for the context target_id : token ID of the target 
    token edge_probs : dict storing cached probabilities {(x, y): prob} n : lookahead depth (number of future tokens) prob_thresh :
      minimum probability to keep a branch device : torch device (defaults to model.device) Returns: paths_probs : list of (path, probability) tuples """ 
    if device is None: 
        device = model.device 
    input_ids = list(input_ids) 
    # --- Step 1: Check if probability already cached --- 
    try: 
        x_token = int(tokenizer.decode(input_ids).strip()) 
        y_token = int(tokenizer.decode([target_id]).strip()) 
    except ValueError: 
        # fallback if tokens are not purely numeric 
        x_token = tokenizer.decode(input_ids).strip() 
        y_token = tokenizer.decode([target_id]).strip() 
    
    if (x_token, y_token) in edge_probs: 
        cached_prob = edge_probs[(x_token, y_token)] 
        # Return as if it was one path reaching the target 
        return [([*input_ids, target_id], cached_prob)] 
    # --- Step 2: If not cached, compute recursively --- 
    results = []
    
        # --- Step 2: If not cached, compute recursively ---
    results = []

    def recurse(ids, depth, cumulative_prob):
        """Recursive exploration up to n tokens ahead."""
        if depth == 0:
            return

        with torch.no_grad():
            tensor_ids = torch.tensor([ids]).to(device)
            outputs = model(tensor_ids)
            logits = outputs.logits[0, -1, :]
            probs = F.softmax(logits, dim=-1)

        # Get top-n probable next tokens
        top_k = 4
        top_probs, top_indices = torch.topk(probs, top_k)

        #print("\nTop probable next tokens:")
        #for rank, (idx, prob) in enumerate(zip(top_indices.tolist(), top_probs.tolist()), 1):
        #    token_str = tokenizer.convert_ids_to_tokens(idx)
        #    print(f"{rank:2d}. Token {idx:<5} ({token_str}) -> P = {prob:.6f}")

        for token_id, p in zip(top_indices.tolist(), top_probs.tolist()):
            if p < prob_thresh:
                continue  # prune low-prob branches

            new_prob = cumulative_prob * p
            new_path = ids + [token_id]



            # If we found the target, store this path
            if token_id == target_id:
                results.append((new_path, new_prob))
                #print(f"results: {results}")
            


            # Continue exploring deeper
            recurse(new_path, depth - 1, new_prob)

    recurse(input_ids, n, 1.0)
    return results

def compute_token_prob_n_steps_cache(model,
    tokenizer,
    input_ids,
    target_id,
    edge_probs,
    n=7,
    top_k=4,
    prob_thresh=0.01,
    device=None,
    cache=None):
    """
    Explore top-k next tokens up to n levels deep and return probabilities
    of all distinct paths that end with target_id.

    If edge_probs already contains the probability for this (x, y) pair,
    it returns it directly without recomputation.

    Parameters:
      model        : trained language model
      tokenizer    : its tokenizer
      input_ids    : list of token IDs for the context
      target_id    : token ID of the target token
      edge_probs   : dict storing cached probabilities {(x, y): prob}
      n            : lookahead depth (number of future tokens)
      prob_thresh  : minimum probability to keep a branch
      device       : torch device (defaults to model.device)
    
    Returns:
      paths_probs  : list of (path, probability) tuples
    """

    if device is None:
        device = model.device
    if cache is None:
        cache = {}
    input_ids = list(input_ids)

    # --- Step 1: Check if probability already cached ---
    try:
        x_token = int(tokenizer.decode(input_ids).strip())
        y_token = int(tokenizer.decode([target_id]).strip())
    except ValueError:
        # fallback if tokens are not purely numeric
        x_token = tokenizer.decode(input_ids).strip()
        y_token = tokenizer.decode([target_id]).strip()
    #print(len(edge_probs))
    
    if (x_token, y_token) in edge_probs:
        cached_prob = edge_probs[(x_token, y_token)]
        # Return as if it was one path reaching the target
        #print(f"inja peida kardam {x_token},{y_token}")
        return [([*input_ids, target_id], cached_prob)]

    # --- Step 2: If not cached, compute recursively ---
    results = []

    def recurse(ids, depth, cumulative_prob, past=None):
        """Recursive exploration up to n tokens ahead."""
        if depth == 0:
            return
        #print(f"Depth = {depth}")
        key = tuple(ids)
        if key in cache:
            logits, next_past = cache[key]
        else:
            with torch.no_grad():
                if past is None:
                    tensor_ids = torch.tensor([ids], dtype=torch.long).to(device)
                    outputs = model(tensor_ids, use_cache=True)
                else:
                    last_token = torch.tensor([[ids[-1]]], dtype=torch.long).to(device)
                    outputs = model(last_token, past_key_values=past, use_cache=True)
                logits = outputs.logits[0, -1, :]
                next_past = outputs.past_key_values
            cache[key] = (logits, next_past)

        probs = F.softmax(logits, dim=-1)
        top_probs, top_indices = torch.topk(probs, top_k)

        # Get top-n probable next tokens

        #print("\nTop probable next tokens:")
        #for rank, (idx, prob) in enumerate(zip(top_indices.tolist(), top_probs.tolist()), 1):
        #    token_str = tokenizer.convert_ids_to_tokens(idx)
        #    print(f"{rank:2d}. Token {idx:<5} ({token_str}) -> P = {prob:.6f}")

        for token_id, p in zip(top_indices.tolist(), top_probs.tolist()):
            if p < prob_thresh:
                continue  # prune low-prob branches

            new_prob = cumulative_prob * p
            new_path = ids + [token_id]

            if token_id == target_id:
                results.append((new_path, new_prob))
                # also store this probability for reuse
                edge_probs[(x_token, y_token)] = edge_probs.get((x_token, y_token), 0) + new_prob

            # get next past quickly (from cache or compute)
            new_key = tuple(new_path)
            if new_key not in cache:
                with torch.no_grad():
                    token_tensor = torch.tensor([[token_id]], dtype=torch.long).to(device)
                    out = model(token_tensor, past_key_values=next_past, use_cache=True)
                    cache[new_key] = (out.logits[0, -1, :], out.past_key_values)
                    next_past_for_child = out.past_key_values
            else:
                _, next_past_for_child = cache[new_key]

            recurse(new_path, depth - 1, new_prob, past=next_past_for_child)
            



    # initialize recursion by computing past for root prefix
    root_key = tuple(input_ids)
    if root_key not in cache:
        with torch.no_grad():
            tensor_ids = torch.tensor([input_ids], dtype=torch.long).to(device)
            out = model(tensor_ids, use_cache=True)
            cache[root_key] = (out.logits[0, -1, :], out.past_key_values)

    root_logits, root_past = cache[root_key]
    recurse(input_ids, n, 1.0, past=root_past)
    #print(results)
    return results

def build_graph_from_sequences(file_path): 
    """ Builds a directed graph where an edge x -> y means y appeared after x in at least one sequence from the file. """ 
    G = nx.DiGraph() 
    with open(file_path, 'r') as f: 
        for line in f: 
            # Parse sequence of integers 
            seq = [int(x) for x in line.strip().split() if x.strip()] 
            # For each ordered pair (x, y) where y occurs after x 
            for i in range(len(seq)): 
                for j in range(i + 1, len(seq)): 
                    x, y = seq[i], seq[j] 
                    #x_id = tokenizer.encode(str(x)) 
                    #if (x!=2 and y!=2): 
                    #    p_y_given_x = compute_token_prob_n_steps(model, tokenizer, x_id, y) 
                    #    p_y_given_x_total = sum(r[1] for r in p_y_given_x) 
                    #    if (p_y_given_x_total>0.5) : 
                    G.add_edge(x, y)
    return G

def build_graph_from_sequences_MI(file_path, model, tokenizer, edge_probs, threshold=0.2, distance = 7, 
                                  graph_output="graph_output.graphml",
                                  probs_output="edge_probs.json"):
    """
    Builds a directed graph where an edge x -> y is added if Mutual Information (MI) exceeds threshold.
    P(y|x) is computed and stored in edge_probs. Edges are only added if MI > MI_threshold.
    """
    G = nx.DiGraph()

    with open(file_path, 'r') as f: 
        for line in f: 
            print(line)
            # Parse sequence of integers 
            seq = [int(x) for x in line.strip().split() if x.strip()] 
            # For each ordered pair (x, y) where y occurs after x 
            for i in range(len(seq)): 
                for j in range(i + 1, min(len(seq),distance)): 
                    x, y = seq[i], seq[j]         
                    if x == y or (x, y) in edge_probs:
                        continue  # skip self-loop or already computed edges

                    # Compute P(y|x) if not already in edge_probs
                    #p_y_given_x_total = edge_probs.get(str(x)+','+str(y))
                    p_y_given_x_total = None
                    if p_y_given_x_total==None:
                        x_id = tokenizer.encode(str(x))
                        p_y_given_x_list = compute_token_prob_n_steps_cache(model, tokenizer, x_id, y, edge_probs)
                        p_y_given_x_total = min(1, sum(r[1] for r in p_y_given_x_list))
                        edge_probs[(x, y)] = p_y_given_x_total
        

                    # Add edge if MI exceeds threshold
                    if (p_y_given_x_total) > threshold:
                        G.add_edge(x, y, weight=p_y_given_x_total)
                        print(f"Edge {x}->{y} added (P(y|x)={p_y_given_x_total:.4f})")
                    else:
                        print(f"Edge {x}->{y} skipped (P(y|x)={p_y_given_x_total:.4f})")

    # --- Save outputs ---
    nx.write_graphml(G, graph_output)
    print(f"📁 Graph saved to: {graph_output}")

    # Save edge probabilities
    #edge_probs_serializable = {f"{x},{y}": p for (x, y), p in edge_probs.items()}
    edge_probs_serializable = {k: p for k, p in edge_probs.items()}
    with open(probs_output, "w") as f:
        json.dump(edge_probs_serializable, f, indent=4)
    print(f"📁 Edge probabilities saved to: {probs_output}")


    return G, edge_probs

def find_controlling_sets_from_direct_edges(G, x, y):
    """
    For each edge (x, y), find controlling set S_xy:
    all nodes that have a *direct* edge to x or y (parents of x or y),
    excluding x and y themselves.
    """
    parents_x = set(G.predecessors(x))
    parents_y = set(G.predecessors(y))

    controlling = (parents_x & parents_y) - {x, y}
    #control_sets[(x, y)] = controlling
    return controlling

# === Custom Numeric Tokenizer ===
class NumericTokenizer(PreTrainedTokenizer):
    def __init__(self, vocab_file, token_to_id_file):
        # Load vocab and token_to_id
        with open(vocab_file, "r") as f:
            self.vocab = json.load(f)
        with open(token_to_id_file, "r") as f:
            self.token_to_id = json.load(f)

        # Invert token_to_id if needed
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}

        # Minimal setup for PreTrainedTokenizerFast
        super().__init__(
            tokenizer_file=None,
            unk_token="<unk>",
            pad_token="<pad>",
            cls_token="<s>",
            sep_token="</s>",
        )

    def _tokenize(self, text):
        # Here: simple whitespace split, you can customize
        return text.split()

    def _convert_token_to_id(self, token):
        return self.token_to_id.get(token, self.token_to_id.get("<unk>", 0))

    def _convert_id_to_token(self, index):
        return self.id_to_token.get(index, "<unk>")

    def get_vocab(self):
        return self.token_to_id

# === Helper: Compute token probability ===
def compute_token_prob(model, input_ids, target_id):
    """Return P(target_id | input_ids) from model."""
    with torch.no_grad():
        outputs = model(torch.tensor([input_ids]).to(model.device))
        logits = outputs.logits[0, -1, :]  # logits for next token
        probs = torch.nn.functional.softmax(logits, dim=-1)
        return probs[target_id].item()


# === Conditional Mutual Information ===
import numpy as np

def conditional_mutual_information(x, y, Z_set, context_Values, model, tokenizer, edge_probs, threshold):
    """
    Compute CMI(X;Y|Z=z) for a specific pair x,y across all z in Z_set
    using the model to compute P(y|x,z).

    Args:
        x, y: the variables to compute CMI for
        Z_set: iterable of Z values
        marginalProbs_dict: dict of dicts, {z: {x: p(x|z)}}
        MI_probs_dict: dict of dicts, {z: {y: p(y|z)}}
        p_z_dict: dict of {z: p(z)}
        model, tokenizer: model and tokenizer objects
        edge_probs: dict to cache P(y|x) probabilities

    Returns:
        CMI_results: dict {z: CMI(x,y|z)}
    """
    CMI_results = {}
    #MI = MI_probs_dict.get(x+','+y)
    #if MI==0:
    #    return True, z,0 
    x_id = int(x)
    y_id = int(y)
    for z in Z_set:
        #p_z = p_z_dict.get(z, 0)
        #p_z = context_Values.get(z)
        try:
            p_z = next(v for c, v in context_Values if c == int(z))
        except:
            continue

        p_x_given_z = edge_probs.get(z+','+x)
        if (p_x_given_z==None):
            print(f"there is not p({x}given{z})")
            continue
        
        p_y_given_z = edge_probs.get(z+','+y)
        if (p_y_given_z ==None):
            print(f"there is not p({y}given{z})")
            continue
        if (p_x_given_z==0)or (p_y_given_z==0):
            continue

        # Encode x and z as context
        #betweenNodes = nodes_between(G,z,x)
    
        z_id = tokenizer.encode(str(z))
        p_y_given_z_x_total=0
        betweenNodes = compute_token_prob_n_steps_cache(model, tokenizer,z_id, int(x), edge_probs)
        for v in betweenNodes:
            p_y_given_z_x_list = compute_token_prob_n_steps_cache(model, tokenizer, v[0], y_id, edge_probs)
            p_y_given_z_x = v[1]*min(1, sum(r[1] for r in p_y_given_z_x_list))
            p_y_given_z_x_total = p_y_given_z_x_total+p_y_given_z_x


        z_x_ids = z_id + [x_id]

        #context_str = f"{x} {z}"  # adjust format as needed
        #x_z_ids = tokenizer.encode(context_str)
        #y_id = tokenizer.encode(str(y))

        # Compute P(y|z,x) using model
        p_y_given_z_x_list = compute_token_prob_n_steps_cache(model, tokenizer, z_x_ids, y_id, edge_probs)
        p_y_given_z_x = min(1, sum(r[1] for r in p_y_given_z_x_list))

        if p_x_given_z > 0 and p_y_given_z_x > 0 and p_y_given_z > 0:
            CMI_xy_z = p_z*p_x_given_z * p_y_given_z_x * np.log(p_y_given_z_x_total / p_y_given_z)
        else:
            CMI_xy_z =0

        CMI_results[z] = CMI_xy_z
    
    p_0 = next((v for c, v in context_Values if c == 0),None)
    if (p_0 != None):
        CMI_results['0'] = edge_probs.get(x+','+y)*p_0
    #Info_diff_ratio =(MI-CMI_xy_z)/MI 
    if (sum(CMI_results.values())<0.01):
            return True, CMI_results.values()
            
    return False, CMI_results.values()
def remove_high_degree_nodes(G, threshold):
    """
    Remove nodes from a directed graph whose in-degree or out-degree exceeds the threshold.

    Parameters:
        G (nx.DiGraph): Input directed graph
        threshold (int): Maximum allowed in-degree or out-degree

    Returns:
        nx.DiGraph: A new graph with the nodes removed
    """
    # Make a copy so we don't modify the original graph
    G_new = G.copy()
    
    # Iterate over nodes and remove those exceeding threshold
    for node in list(G_new.nodes()):
        if G_new.in_degree(node) > threshold or G_new.out_degree(node) > threshold:
            G_new.remove_node(node)
    
    return G_new



#======EnhancedPC======
# === Setup Model and Tokenizer ===
model_dir = "tinyllama-v4" #path to causal llm model
file_path = "final_sequences_NoNoise.txt" # input dataset


vocab_file = f"{model_dir}/vocab.json"
token_to_id_file = f"{model_dir}/token_to_id.json"
tokenizer = NumericTokenizer(vocab_file=vocab_file, token_to_id_file=token_to_id_file)

model = AutoModelForCausalLM.from_pretrained(model_dir, device_map="auto", trust_remote_code=True)
model.eval()


threshold = 0.01  # you can tune this based on experiments

#edge_probs = {}
G, edge_probs = build_graph_from_sequences_MI(file_path, model, tokenizer,edge_probs)

#after you make the graph once you can use this line for next runs
#G = nx.read_graphml("graph_output.graphml") 

#after you make the edge_probs once you can use these lines for next runs
#path = "edge_probs.json"
#with open(path, "r") as f:
#    edge_probs = json.load(f)

BeforeCountDict = analyze_sequences(file_path, pair_file="pair_counts.json", context_file="context_dict.json")

#for next runs after first run
#with open("context_dict.json", "r") as f:
#   BeforeCountDict = json.load(f)

edges_to_remove = []
for x, y in G.edges():
    key = str((int(x), int(y)))  # convert tuple to the same string format "(5, 8)"
    context_value = BeforeCountDict.get(key, [])
    print(f"Context for ({x}, {y}):", context_value)

    if not context_value:
        print (f"empty context value: edge-prob:{edge_probs.get(x+','+y)}")
        edges_to_remove.append((x, y))
        continue

    control_set = find_controlling_sets_from_direct_edges(G,x,y)
    if not control_set:
        print (f"empty control_set: edge-prob:{edge_probs.get(x+','+y)}")
        edges_to_remove.append((x, y))
        continue

    H0, values = conditional_mutual_information(x, y, control_set, context_value, model, tokenizer, edge_probs, threshold )

    values_str = [f"{v:.6f}" for v in values]
    total_high = sum(v for v in values )
    
    if (H0==False):
        print(f"❌ X={x} and Y={y} are conditionally dependent given S={control_set}, value:{values_str} ,sum = {total_high}")

    else:
        print(f"✅ X={x} and Y={y} are conditionally independent given S={control_set} , value:{values_str}, sum = {total_high}")
        edges_to_remove.append((x, y))

G.remove_edges_from(edges_to_remove)

# in last step we remove nodes having high number of input or output n = 6
final_G = remove_high_degree_nodes(G,6)
print("final causal links:")
for u, v in final_G.edges():
    print(f"{u} -> {v}")