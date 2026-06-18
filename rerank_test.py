from FlagEmbedding import FlagReranker

def main():
    model_id = "BAAI/bge-reranker-v2-m3"  # or your chosen reranker
    # Force a single device if you wish: device="cuda:0" or device="cpu"
    reranker = FlagReranker(model_id, use_fp16=True)

    query = "What is vLLM and how is it used?"
    docs = [
        "vLLM is a fast and easy-to-use library for LLM inference and serving.",
        "The Eiffel Tower is located in Paris and is 324 meters tall.",
        "vLLM supports an OpenAI-compatible API server for text generation."
    ]

    pairs = [(query, d) for d in docs]
    scores = reranker.compute_score(pairs, normalize=True)

    for d, s in sorted(zip(docs, scores), key=lambda x: x[1], reverse=True):
        print(f"{s:.3f} | {d}")

if __name__ == "__main__":
    import multiprocessing as mp
    # On Linux/Unix, this avoids the spawn import problem
    try:
        mp.set_start_method("fork")
    except RuntimeError:
        # Start method is already set; safe to ignore
        pass

    # If you're on Windows, optionally:
    # mp.freeze_support()
    main()