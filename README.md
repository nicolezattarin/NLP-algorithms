<p align="center">
  <img src="assets/cover.png" alt="Cover: an open book whose lines turn into tokens and a graph of words" width="100%" />
</p>

# NLP Algorithms

A collection of natural language processing algorithms in Python, from the first steps of preprocessing to language models.

| Folder | Content |
| --- | --- |
| [`tokenization`](tokenization) | [Splitting text into tokens](#tokenization) |
| [`embedding`](embedding) | [Word2Vec embeddings](#embeddings) |
| [`language_modelling/ngram`](language_modelling/ngram) | [N-gram language model](#n-gram-model) |
| [`language_modelling/neural_language_models`](language_modelling/neural_language_models) | [Neural language model](#neural-model) |

Each folder includes small text files to try the code.

## Installation

```bash
git clone https://github.com/nicolezattarin/NLP-algorithms.git
cd NLP-algorithms
pip install nltk tokenizers torch scikit-learn matplotlib seaborn tqdm dill requests
```

The code was written with NLTK 3.4.

## Tokenization

Tokenization splits a text into smaller units, called tokens. It is the first step of most NLP models, and good tokens make the text easier to learn from.

[`tokenization.py`](tokenization/tokenization.py) gives quick access to the tokenizers of the Natural Language Toolkit (NLTK), for words, punctuation and sentences, and to a byte-pair encoding (BPE) tokenizer.

```python
# run from the tokenization folder
from tokenization import nltk_tokenize

nltk_tokenize("The food was great. We will come back!", tokenization_type="word")
```

## Embeddings

Models work with numbers, so each word has to become a vector. Word2Vec uses a neural network to learn these vectors, and places words with a similar meaning close to each other.

[`skipgram.py`](embedding/skipgram.py) wraps the skip-gram version of Word2Vec in one class that prepares the text and trains the model. It is adapted from this [Udacity example](https://github.com/udacity/deep-learning-v2-pytorch/tree/master/word2vec-embeddings).

```bash
cd embedding
python example.py
```

<p align="center">
  <img src="embedding/embeddings.png" alt="Word embeddings in two dimensions" width="300" />
  <img src="embedding/skipgram_loss.png" alt="Training loss" width="400" />
</p>
<p align="center"><em>Embeddings and training loss after 500 epochs on the test corpus.</em></p>

## Language modelling

A language model assigns a probability to a text. It can predict the next word in a sentence, and so it can also generate new text.

### N-gram model

This classical model does not use neural networks. It estimates the probability of a word from the N-1 words before it.

```bash
cd language_modelling/ngram
python sandbox.py
```

### Neural model

This version predicts the next word with a feedforward network. See [`example.py`](language_modelling/neural_language_models/example.py) for how to use it.

> [!NOTE]
> Training has a known issue that still has to be fixed.

## License

Released under the [GNU General Public License](LICENSE).
