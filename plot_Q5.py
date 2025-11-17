import re
import matplotlib.pyplot as plt

# === Your transformer run log (already pasted here) ===
LOG_TEXT = """
aria@10-17-30-3 Pico-LLM % python3 pico_llm.py \
  --block_size 64 \
  --max_steps_per_epoch 10 \
  --tinystories_weight 0.0 \
  --input_files 3seqs.txt \
  --device_id cpu
Using device: cpu, block_size=64, kgram_k=3, chunk_size=1, embed_size=1024
TinyStories weight=0 => skipping TinyStories.
Vocab size: 50257
Reading custom text file: 3seqs.txt
Custom input files: 3333 sequences loaded.

=== Training model: transformer ===

[transformer] Generating sample text (greedy) at epoch=1, step=1...
 Greedy Sample: Once upon a 8 16 32 8 16 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22
 Annotated: Once upon a 8 16 32 8 16 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22

[transformer] Generating sample text (top-p=0.95) at epoch=1, step=1...
 Top-p (p=0.95) Sample: Once upon a pane lows LaosMOiologistunction BDestablishedwearfellefficients Walker Comerians millionollah SanctuaryUsage recru automakers
 Annotated: Once upon a pane lows LaosMOiologistunction BDestablishedwearfellefficients Walker Comerians millionollah SanctuaryUsage recru automakers

[transformer] Generating sample text (top-p=1.0) at epoch=1, step=1...
 Top-p (p=1.0) Sample: Once upon a Jones amazed embracing rotor Colleg interoperneed sole mastermind presents � sle boredomistani backdrop coordinatesagneticedience Purposeoths
 Annotated: Once upon a Jones amazed embracing rotor Colleg interoperneed sole mastermind presents � sle boredomistani backdrop coordinatesagneticedience Purposeoths

[transformer] Attention weights (block 0) shape: (1, 2, 22, 22)
[transformer] Head 0 attention for last token (first 10 values): [0.03077735 0.07929853 0.05988843 0.0350639  0.02738835 0.03101247
 0.03098691 0.04227479 0.04737216 0.06590115]
[transformer] Reached max_steps_per_epoch=10, ending epoch 1 early.
[transformer] *** End of Epoch 1 *** Avg Loss: 1.8339
[transformer] Reached max_steps_per_epoch=10, ending epoch 2 early.
[transformer] *** End of Epoch 2 *** Avg Loss: 0.0124
[transformer] Reached max_steps_per_epoch=10, ending epoch 3 early.
[transformer] *** End of Epoch 3 *** Avg Loss: 0.0100
[transformer] Final sample (greedy) from prompt: 'Once upon a'
Once upon a 8 16 32 64 128 256 512 1024 2048 4096 8192 16384 32768 65536 1310
Annotated:
Once upon a 8 16 32 64 128 256 512 1024 2048 4096 8192 16384 32768 65536 1310

[transformer] Final sample (top-p=0.95) from prompt: 'Once upon a'
Once upon a 8 16 32 64 128 256 512 1024 2048 4096 8192 16384 32768 65536 1310
Annotated:
Once upon a 8 16 32 64 128 256 512 1024 2048 4096 8192 16384 32768 65536 1310

[transformer] Final sample (top-p=1.0) from prompt: 'Once upon a'
Once upon a 6 8 10 12 14 16 18 20 22 24 26 28 30 32 34 36 38 40 42 44
Annotated:
Once upon a 6 8 10 12 14 16 18 20 22 24 26 28 30 32 34 36 38 40 42 44
--------------------------------------------------

*** I'm feeling great today! Hope you're well, too. ***
aria@10-17-30-3 Pico-LLM %
"""

OUTPUT_PNG = "q5_attention_head0_last_token.png"

def extract_attention_vector():
    """
    Find the 'Head 0 attention for last token' line in LOG_TEXT and
    return the numbers inside the [...] as a list of floats.
    Works even though the vector spans multiple lines.
    """
    # Regex: find 'Head 0 attention...' then the bracketed numbers (across newlines)
    pattern = r"Head 0 attention.*?\[([0-9eE\.\s\+\-]+)\]"
    m = re.search(pattern, LOG_TEXT, re.DOTALL)
    if not m:
        raise RuntimeError("Could not find attention vector in LOG_TEXT.")

    numbers_str = m.group(1)
    values = [float(x) for x in numbers_str.split()]
    return values

def plot_attention(values, output_path: str):
    """
    Simple bar plot: attention weight vs position index.
    """
    positions = list(range(1, len(values) + 1))

    plt.figure(figsize=(8, 4))
    plt.bar(positions, values)
    plt.xlabel("Position in sequence (token index)")
    plt.ylabel("Attention weight")
    plt.title("Head 0 attention for last token (block 0)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()

def main():
    values = extract_attention_vector()
    print(f"Extracted {len(values)} attention weights:")
    print(values)
    plot_attention(values, OUTPUT_PNG)
    print(f"Saved attention plot to: {OUTPUT_PNG}")

if __name__ == "__main__":
    main()