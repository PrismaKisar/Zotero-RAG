import pytest

from zotero_rag.app.chat_title import chat_title


@pytest.mark.parametrize("question, title", [
    ("What is dense passage retrieval?", "Dense passage retrieval"),
    ("what are the limitations of BM25 ?", "Limitations of BM25"),
    ("What’s a transformer?", "Transformer"),
    ("Can you explain how reranking works?", "How reranking works"),
    ("Could you please tell me what is the role of fine-tuning?", "Role of fine-tuning"),
    ("Tell me more about\n  recall", "Recall"),
    ("What is mBERT?", "mBERT"),
    ("Cos'è il dense retrieval?", "Dense retrieval"),
    ("Che cosa sono gli embedding?", "Embedding"),
    ("Qual è l'effetto del reranking?", "Effetto del reranking"),
    ("Quali sono i limiti di BM25?", "Limiti di BM25"),
    ("Mi puoi spiegare come funziona BM25?", "Come funziona BM25"),
])
def test_an_opening_that_says_nothing_is_dropped(question, title):
    assert chat_title(question) == title


@pytest.mark.parametrize("question, title", [
    ("Does reranking improve recall?", "Does reranking improve recall"),
    ("What is it about?", "What is it about"),
    ("What are the authors proposing?", "What are the authors proposing"),
    ("What is BM25 used for?", "What is BM25 used for"),
    ("What is used to train BERT?", "What is used to train BERT"),
    ("What is recall? How is it measured?", "What is recall? How is it measured"),
    ("Can you tell me if reranking helps?", "Can you tell me if reranking helps"),
    ("Cosa è stato misurato?", "Cosa è stato misurato"),
    ("Cosa e perché misurano?", "Cosa e perché misurano"),
    ("Whatever is measured?", "Whatever is measured"),
    ("Explainable AI", "Explainable AI"),
    ("What is", "What is"),
    ("???", "???"),
])
def test_a_question_that_needs_its_opening_keeps_it(question, title):
    assert chat_title(question) == title
