import numpy as np
import joblib
import sys
from data_loader import text_to_vector
from classifier import CommentClassifier


def load_classifier_and_dict():
    try:
        classifier = CommentClassifier()
        classifier.load_model('modelo_classificador.pkl')
        word_dict = joblib.load('word_dict.pkl')
        return classifier, word_dict
    except FileNotFoundError:
        print("ERRO: Modelo não encontrado. Execute main.py primeiro para treinar o modelo.")
        sys.exit(1)


def classify_text(text, classifier, word_dict):
    text_vector = text_to_vector(text, word_dict)
    text_vector = text_vector.reshape(1, -1)
    
    prediction = classifier.predict(text_vector)[0]
    probabilities = classifier.predict_proba(text_vector)[0]
    
    return prediction, probabilities


def interactive_mode():
    print("="*60)
    print("Ferramenta de Classificação de Comentários")
    print("="*60)
    print("\nDigite comentários para classificar (digite 'sair' para encerrar)\n")
    
    classifier, word_dict = load_classifier_and_dict()
    
    while True:
        try:
            text = input("Comentário: ").strip()
            
            if text.lower() in ['sair', 'exit', 'quit', 'q']:
                print("\nEncerrando...")
                break
            
            if not text:
                continue
            
            prediction, probabilities = classify_text(text, classifier, word_dict)
            
            label = "POSITIVO" if prediction == 1 else "NEGATIVO"
            prob_positive = probabilities[1] * 100
            prob_negative = probabilities[0] * 100
            
            print(f"\n  Resultado: {label}")
            print(f"  Probabilidade Positivo: {prob_positive:.2f}%")
            print(f"  Probabilidade Negativo: {prob_negative:.2f}%")
            print()
            
        except KeyboardInterrupt:
            print("\n\nEncerrando...")
            break
        except Exception as e:
            print(f"\nERRO: {e}\n")


def single_classification(text):
    classifier, word_dict = load_classifier_and_dict()
    prediction, probabilities = classify_text(text, classifier, word_dict)
    
    label = "POSITIVO" if prediction == 1 else "NEGATIVO"
    prob_positive = probabilities[1] * 100
    
    print(f"Resultado: {label} (Confiança: {prob_positive:.2f}%)")
    return prediction, probabilities


if __name__ == '__main__':
    if len(sys.argv) > 1:
        text = ' '.join(sys.argv[1:])
        single_classification(text)
    else:
        interactive_mode()
