<p align="center">
  <img src="assets/cover.png" alt="Words that most often follow the word the, with line thickness by probability" width="100%" />
</p>

# Natural Language Processing algorithms
This repository contains a collection of Natural Language Processing algorithms, starting from the basic preprocessing and embedding algorithms to actual NLP models.

Before you start, please make sure you have the required packages installed, it is sufficient to run in your environment:

```bash
sh install.sh
```
in order to install all the required packages, whose complete list is in the requirements.txt file.

The repository is divided into different folders, each of which contains the algorithms, examples and basic datasets to test the model proposed.

## Overview
### Tokenization
The tokenization is the first step of the preprocessing, it is the process of breaking the text into a sequence of tokens. It is indeed a very important step in any NLP model, since it allows to clean up the corpus and make it easier for any other algorithm to learn from it.
In [tokenization](https://github.com/nicolezattarin/NLP-algorithms/tree/main/tokenization) we exemplify the use of several packages from the Natural Language Toolkit (NLTK) and provide functions for fast access to those methods.

### Embedding
In order to deal with words in any NLP model, we need to embed them into a vector space. We provide an interface that implements a particular type of model called Word2Vec, which uses NN to find vector representations of words on the basis of their semantic meaning.
In particular, we rearranged the code available [here](https://github.com/udacity/deep-learning-v2-pytorch/tree/master/word2vec-embeddings) in a class that performs an automatic preprocessing of the corpus and provides an easy interface to create and train the model.

An example of possible results from training follows (trained with 500 epochs on the test corpus provided):
<p float="center">
  <img src="embedding/embeddings.png" width="300" />
  <img src="embedding/skipgram_loss.png" width="400" />
</p>
 
### Language Modelling
Language modeling is the task of predicting which word comes next in a sequence of words, these models can be seen as generative models that assign probability to a piece of text. 
#### Ngram model 
A classical, in the sense that it does not rely on NN, but still interesting model is represented by the NGram model. The idea behind the Ngram model is to approximate the probability of a word by conditioning only on the past N-1 words.
In [ngram](https://github.com/nicolezattarin/NLP-algorithms/tree/main/language_modelling/ngram) we provide an interface to train and test a classical language model: NGram model. 

#### Neural Language Model
A neural language model is a generative model that uses a sequence of words as input to predict the following word. We provide a class that implements a neural language model based on a feed forward NN. See [neural_language_model](https://github.com/nicolezattarin/NLP-algorithms/tree/main/language_modelling/neural_language_models) for more details.

> **Note**: there is a known issue in the training that still has to be fixed.

