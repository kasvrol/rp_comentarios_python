import numpy as np
from data_loader import load_text_vectors, load_labels
from classifier import CommentClassifier
from sklearn.model_selection import train_test_split


def test_with_real_data():
    print("="*60)
    print("Teste com Dados Reais do Conjunto")
    print("="*60)
    
    print("\nCarregando dados...")
    text_vectors = load_text_vectors('WTEXpc.dat')
    labels = load_labels('CLtx.dat')
    
    try:
        classifier = CommentClassifier()
        classifier.load_model('modelo_classificador.pkl')
    except FileNotFoundError:
        print("ERRO: Modelo não encontrado. Execute main.py primeiro.")
        return
    
    X_train, X_test, y_train, y_test = train_test_split(
        text_vectors, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"\nTestando com {len(X_test)} textos do conjunto de teste...")
    
    predictions = classifier.predict(X_test)
    probabilities = classifier.predict_proba(X_test)
    
    from sklearn.metrics import accuracy_score, confusion_matrix
    
    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    
    print(f"\nResultados:")
    print(f"  Acurácia: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\nMatriz de Confusão:")
    print(f"                Predito")
    print(f"              Neg  Pos")
    print(f"  Real Neg    {cm[0][0]:4d} {cm[0][1]:4d}")
    print(f"       Pos    {cm[1][0]:4d} {cm[1][1]:4d}")
    
    print(f"\n--- Análise de Exemplos ---\n")
    
    false_positives = np.where((y_test == 0) & (predictions == 1))[0][:3]
    if len(false_positives) > 0:
        print("Falsos Positivos (Negativos classificados como Positivos):")
        for idx in false_positives:
            prob = probabilities[idx][1] * 100
            print(f"  Texto {idx}: Probabilidade Positivo = {prob:.2f}%")
    
    false_negatives = np.where((y_test == 1) & (predictions == 0))[0][:3]
    if len(false_negatives) > 0:
        print("\nFalsos Negativos (Positivos classificados como Negativos):")
        for idx in false_negatives:
            prob = probabilities[idx][0] * 100
            print(f"  Texto {idx}: Probabilidade Negativo = {prob:.2f}%")
    
    print("\n" + "="*60)
    print("Conclusão:")
    if accuracy > 0.7:
        print("✓ Modelo está funcionando bem com dados reais")
        print("  O problema pode ser com os textos de teste específicos")
    else:
        print("⚠ Modelo pode precisar de ajustes")
    print("="*60)


if __name__ == '__main__':
    test_with_real_data()
