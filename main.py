import numpy as np
from data_loader import (
    load_words, load_word_vectors, load_text_vectors, 
    load_labels, create_word_dict, text_to_vector
)
from classifier import CommentClassifier, compare_models


def main():
    print("="*60)
    print("Sistema de Classificação de Comentários")
    print("="*60)
    
    print("\n[1/4] Carregando dados...")
    words = load_words('PALAVRASpc.txt')
    word_vectors = load_word_vectors('WWRDpc.dat')
    text_vectors = load_text_vectors('WTEXpc.dat')
    labels = load_labels('CLtx.dat')
    
    print(f"  - Palavras carregadas: {len(words)}")
    print(f"  - Vetores de palavras: {word_vectors.shape}")
    print(f"  - Vetores de textos: {text_vectors.shape}")
    print(f"  - Classificações: {labels.shape}")
    print(f"  - Comentários positivos: {np.sum(labels == 1)} ({np.sum(labels == 1)/len(labels)*100:.2f}%)")
    print(f"  - Comentários negativos: {np.sum(labels == 0)} ({np.sum(labels == 0)/len(labels)*100:.2f}%)")
    
    print("\n[2/4] Comparando modelos de classificação...")
    results = compare_models(text_vectors, labels, test_size=0.2)
    
    print("\n[3/4] Selecionando melhor modelo...")
    best_model_type = max(results.keys(), 
                         key=lambda k: results[k]['metrics']['f1_score'])
    best_classifier = results[best_model_type]['classifier']
    
    print(f"\nMelhor modelo: {best_model_type}")
    print(f"  Acurácia: {results[best_model_type]['metrics']['accuracy']:.4f}")
    print(f"  F1-Score: {results[best_model_type]['metrics']['f1_score']:.4f}")
    
    print("\n[4/4] Salvando modelo...")
    best_classifier.save_model('modelo_classificador.pkl')
    
    word_dict = create_word_dict(words, word_vectors)
    import joblib
    joblib.dump(word_dict, 'word_dict.pkl')
    print("Dicionário de palavras salvo em word_dict.pkl")
    
    print("\n" + "="*60)
    print("Treinamento concluído!")
    print("="*60)
    
    return best_classifier, word_dict, results


if __name__ == '__main__':
    main()
