import numpy as np


def load_words(filepath='PALAVRASpc.txt'):
    words = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            word = line.strip()
            if word:
                words.append(word)
    return words


def load_word_vectors(filepath='WWRDpc.dat'):
    vectors = []
    with open(filepath, 'r') as f:
        for line in f:
            if line.strip():
                values = [float(x) for x in line.strip().split()]
                vectors.append(values)
    return np.array(vectors)


def load_text_vectors(filepath='WTEXpc.dat'):
    vectors = []
    with open(filepath, 'r') as f:
        for line in f:
            if line.strip():
                values = [float(x) for x in line.strip().split()]
                vectors.append(values)
    return np.array(vectors)


def load_labels(filepath='CLtx.dat'):
    labels = []
    with open(filepath, 'r') as f:
        for line in f:
            if line.strip():
                label = float(line.strip())
                labels.append(int(label))
    return np.array(labels)


def create_word_dict(words, word_vectors):
    return {word: word_vectors[i] for i, word in enumerate(words)}


def text_to_vector(text, word_dict):
    text_upper = text.upper()
    words_in_text = text_upper.split()
    
    found_vectors = []
    for word in words_in_text:
        word_clean = word.strip('.,!?;:()[]{}"\'-')
        if word_clean in word_dict:
            found_vectors.append(word_dict[word_clean])
    
    if len(found_vectors) == 0:
        return np.zeros(100)
    
    return np.mean(found_vectors, axis=0)
