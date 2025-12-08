import numpy as np
from data_loader import text_to_vector, create_word_dict, load_words, load_word_vectors
from classifier import CommentClassifier
import joblib


def analyze_text_words(text, word_dict):
    text_upper = text.upper()
    words_in_text = text_upper.split()
    found_words = []
    missing_words = []
    
    for word in words_in_text:
        word_clean = word.strip('.,!?;:()[]{}"\'-')
        if word_clean in word_dict:
            found_words.append(word_clean)
        else:
            missing_words.append(word_clean)
    
    return found_words, missing_words


def test_new_texts():
    print("="*60)
    print("Teste com Novos Textos")
    print("="*60)
    
    try:
        classifier = CommentClassifier()
        classifier.load_model('modelo_classificador.pkl')
        word_dict = joblib.load('word_dict.pkl')
    except FileNotFoundError:
        print("ERRO: Modelo não encontrado. Execute main.py primeiro.")
        return
    
    test_texts_positive = [
        "PRODUTO BOM QUALIDADE EXCELENTE RECOMENDO",
        "SATISFEITO COMPRA OTIMO ATENDIMENTO",
        "PRODUTO PRIMEIRA SUPEROU EXPECTATIVAS",
        "INCRIVEL VALE PENA ADOREI",
        "BOM PRODUTO QUALIDADE RECOMENDO SATISFEITO"
    ]
    
    test_texts_negative = [
        "PRODUTO RUIM NAO RECOMENDO PESSIMO",
        "QUALIDADE PESSIMA DECEPCIONADO RUIM",
        "ATENDIMENTO TERRIVEL NAO COMPREM",
        "PRODUTO QUEBROU RAPIDAMENTE RUIM",
        "NAO VALE PRECO CARO QUALIDADE RUIM"
    ]
    
    print("\nVerificando palavras comuns no dicionário...")
    common_words = ['PRODUTO', 'BOM', 'QUALIDADE', 'EXCELENTE', 'RECOMENDO', 
                    'SATISFEITO', 'OTIMO', 'ATENDIMENTO', 'RUIM', 'NAO', 
                    'PESSIMA', 'TERRIVEL', 'DECEPCIONADO', 'QUEBROU', 'CARO', 'PRECO']
    found_common = [w for w in common_words if w in word_dict]
    print(f"Palavras encontradas no dicionário: {len(found_common)}/{len(common_words)}")
    print(f"→ {', '.join(found_common[:10])}")
    print()
    
    print("\n--- Testando Textos POSITIVOS ---\n")
    correct_positive = 0
    for i, text in enumerate(test_texts_positive, 1):
        found_words, missing_words = analyze_text_words(text, word_dict)
        text_vector = text_to_vector(text, word_dict).reshape(1, -1)
        prediction = classifier.predict(text_vector)[0]
        probabilities = classifier.predict_proba(text_vector)[0]
        
        result = "✓ CORRETO" if prediction == 1 else "✗ INCORRETO"
        if prediction == 1:
            correct_positive += 1
        
        print(f"{i}. {text}")
        print(f"   Palavras encontradas: {len(found_words)}/{len(found_words) + len(missing_words)}")
        if found_words:
            print(f"   → {', '.join(found_words[:5])}{'...' if len(found_words) > 5 else ''}")
        if missing_words:
            print(f"   Palavras não encontradas: {', '.join(missing_words[:3])}{'...' if len(missing_words) > 3 else ''}")
        print(f"   Resultado: {'POSITIVO' if prediction == 1 else 'NEGATIVO'}")
        print(f"   Confiança: {probabilities[1]*100:.2f}%")
        print(f"   {result}\n")
    
    print("\n--- Testando Textos NEGATIVOS ---\n")
    correct_negative = 0
    for i, text in enumerate(test_texts_negative, 1):
        found_words, missing_words = analyze_text_words(text, word_dict)
        text_vector = text_to_vector(text, word_dict).reshape(1, -1)
        prediction = classifier.predict(text_vector)[0]
        probabilities = classifier.predict_proba(text_vector)[0]
        
        result = "✓ CORRETO" if prediction == 0 else "✗ INCORRETO"
        if prediction == 0:
            correct_negative += 1
        
        print(f"{i}. {text}")
        print(f"   Palavras encontradas: {len(found_words)}/{len(found_words) + len(missing_words)}")
        if found_words:
            print(f"   → {', '.join(found_words[:5])}{'...' if len(found_words) > 5 else ''}")
        if missing_words:
            print(f"   Palavras não encontradas: {', '.join(missing_words[:3])}{'...' if len(missing_words) > 3 else ''}")
        print(f"   Resultado: {'POSITIVO' if prediction == 1 else 'NEGATIVO'}")
        print(f"   Confiança: {probabilities[0]*100:.2f}%")
        print(f"   {result}\n")
    
    total = len(test_texts_positive) + len(test_texts_negative)
    correct = correct_positive + correct_negative
    accuracy = correct / total * 100
    
    print("="*60)
    print("RESUMO DOS TESTES")
    print("="*60)
    print(f"Textos Positivos: {correct_positive}/{len(test_texts_positive)} corretos")
    print(f"Textos Negativos: {correct_negative}/{len(test_texts_negative)} corretos")
    print(f"Acurácia Geral: {accuracy:.2f}% ({correct}/{total})")
    print("="*60)
    
    if correct_negative == 0:
        print("\n⚠️  ATENÇÃO: Todos os textos negativos foram classificados como POSITIVO")
        print("Possíveis causas:")
        print("  1. Palavras negativas não estão no dicionário")
        print("  2. Modelo pode estar tendendo a classificar tudo como positivo")
        print("  3. Vetores de palavras negativas podem não estar bem representados")
        print("\nSugestão: Teste com textos mais longos ou palavras diferentes.")
        print("          O modelo funciona melhor com textos que têm mais palavras")
        print("          encontradas no dicionário.")
    print()


if __name__ == '__main__':
    test_new_texts()
