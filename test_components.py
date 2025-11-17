import torch
import tiktoken

# Import your code
from pico_llm import (
    KGramMLPSeqModel,
    nucleus_sampling,
    TransformerModel,
    LSTMSeqModel
)

##########################################
# TEST Q2: KGRAM MLP MODEL
##########################################
def test_kgram():
    print("\n=== Testing KGramMLPSeqModel ===")
    vocab_size = 50
    k = 3
    embed = 32

    model = KGramMLPSeqModel(vocab_size=vocab_size, k=k, embed_size=embed, num_inner_layers=1)
    
    seq_len = 8
    batch = 4
    tokens = torch.randint(0, vocab_size, (seq_len, batch))

    logits = model(tokens)
    print("Logits shape:", logits.shape)

    assert logits.shape == (seq_len, batch, vocab_size)
    print("KGramMLPSeqModel ✓ PASS")

##########################################
# TEST Q3: NUCLEUS SAMPLING
##########################################
def test_nucleus_sampling():
    print("\n=== Testing nucleus_sampling ===")

    logits = torch.randn(100)
    p_values = [0.50, 0.80, 0.95]

    for p in p_values:
        tok = nucleus_sampling(logits, p=p)
        print(f"Top-p={p} → sampled token: {tok}")
        assert isinstance(tok, int)

    print("nucleus_sampling ✓ PASS")

##########################################
# TEST Q4: TRANSFORMER FORWARD PASS
##########################################
def test_transformer():
    print("\n=== Testing TransformerModel ===")
    
    vocab = 100
    seq_len = 10
    batch = 2

    model = TransformerModel(vocab_size=vocab, d_model=64, n_heads=4, n_blocks=2)
    tokens = torch.randint(0, vocab, (seq_len, batch))

    logits = model(tokens)
    print("Transformer logits shape:", logits.shape)

    assert logits.shape == (seq_len, batch, vocab)
    print("TransformerModel forward ✓ PASS")

##########################################
# TEST GENERATION WITHOUT TRAINING
##########################################
def test_generate_text():
    print("\n=== Testing generate_text path ===")
    enc = tiktoken.get_encoding("gpt2")
    vocab = enc.n_vocab

    model = LSTMSeqModel(vocab_size=vocab, embed_size=64, hidden_size=64)

    # dummy prompt
    tokens = enc.encode("hello")
    inp = torch.tensor(tokens).unsqueeze(1)

    from pico_llm import generate_text

    txt, annotated = generate_text(model, enc, "hello", max_new_tokens=5, device="cpu", top_p=None)
    print("Generated text:", txt)
    print("Annotated:", annotated)

    print("generate_text ✓ PASS")


##########################################
# RUN ALL TESTS
##########################################
if __name__ == "__main__":
    test_kgram()
    test_nucleus_sampling()
    test_transformer()
    test_generate_text()
    print("\n=== ALL TESTS PASSED ===\n")
