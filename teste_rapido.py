import sys
import os


def test_imports():
    print("1. Testando importações...")
    try:
        import numpy as np
        import sklearn
        import joblib
        print("   ✓ Todas as bibliotecas importadas com sucesso")
        return True
    except ImportError as e:
        print(f"   ✗ Erro ao importar: {e}")
        print("   Execute: pip install -r requirements.txt")
        return False


def test_data_files():
    print("\n2. Verificando arquivos de dados...")
    required_files = [
        'PALAVRASpc.txt',
        'WWRDpc.dat',
        'WTEXpc.dat',
        'CLtx.dat'
    ]
    
    all_exist = True
    for file in required_files:
        if os.path.exists(file):
            print(f"   ✓ {file} encontrado")
        else:
            print(f"   ✗ {file} NÃO encontrado")
            all_exist = False
    
    return all_exist


def test_data_loading():
    print("\n3. Testando carregamento de dados...")
    try:
        from data_loader import load_words, load_word_vectors, load_text_vectors, load_labels
        
        words = load_words('PALAVRASpc.txt')
        word_vectors = load_word_vectors('WWRDpc.dat')
        text_vectors = load_text_vectors('WTEXpc.dat')
        labels = load_labels('CLtx.dat')
        
        print(f"   ✓ {len(words)} palavras carregadas")
        print(f"   ✓ {word_vectors.shape} vetores de palavras")
        print(f"   ✓ {text_vectors.shape} vetores de textos")
        print(f"   ✓ {len(labels)} classificações")
        print(f"   ✓ {sum(labels == 1)} positivos, {sum(labels == 0)} negativos")
        
        return True
    except Exception as e:
        print(f"   ✗ Erro ao carregar dados: {e}")
        return False


def test_model_files():
    print("\n4. Verificando modelo treinado...")
    model_file = 'modelo_classificador.pkl'
    dict_file = 'word_dict.pkl'
    
    if os.path.exists(model_file) and os.path.exists(dict_file):
        print(f"   ✓ {model_file} encontrado")
        print(f"   ✓ {dict_file} encontrado")
        return True
    else:
        print(f"   ⚠ Modelo não encontrado. Execute: python3 main.py")
        return False


def test_classification():
    if not (os.path.exists('modelo_classificador.pkl') and 
            os.path.exists('word_dict.pkl')):
        print("\n5. Pulando teste de classificação (modelo não treinado)")
        return None
    
    print("\n5. Testando classificação...")
    try:
        from classifier import CommentClassifier
        from data_loader import text_to_vector, create_word_dict, load_words, load_word_vectors
        import joblib
        
        classifier = CommentClassifier()
        classifier.load_model('modelo_classificador.pkl')
        word_dict = joblib.load('word_dict.pkl')
        
        text_pos = "Excelente produto, muito bom"
        vector = text_to_vector(text_pos, word_dict).reshape(1, -1)
        pred = classifier.predict(vector)[0]
        proba = classifier.predict_proba(vector)[0]
        
        print(f"   Teste 1: '{text_pos}'")
        print(f"   → Resultado: {'POSITIVO' if pred == 1 else 'NEGATIVO'}")
        print(f"   → Confiança: {proba[1]*100:.2f}%")
        
        text_neg = "Produto ruim, não recomendo"
        vector = text_to_vector(text_neg, word_dict).reshape(1, -1)
        pred = classifier.predict(vector)[0]
        proba = classifier.predict_proba(vector)[0]
        
        print(f"   Teste 2: '{text_neg}'")
        print(f"   → Resultado: {'POSITIVO' if pred == 1 else 'NEGATIVO'}")
        print(f"   → Confiança: {proba[0]*100:.2f}%")
        
        print("   ✓ Classificação funcionando!")
        return True
    except Exception as e:
        print(f"   ✗ Erro na classificação: {e}")
        return False


def main():
    print("="*60)
    print("TESTE RÁPIDO DO SISTEMA")
    print("="*60)
    
    results = {
        'imports': test_imports(),
        'data_files': test_data_files(),
        'data_loading': test_data_loading(),
        'model_files': test_model_files(),
        'classification': test_classification()
    }
    
    print("\n" + "="*60)
    print("RESUMO")
    print("="*60)
    
    critical = ['imports', 'data_files', 'data_loading']
    all_critical_ok = all(results[k] for k in critical if k in results)
    
    if all_critical_ok:
        print("✓ Sistema básico funcionando!")
        if results.get('model_files'):
            if results.get('classification'):
                print("✓ Modelo treinado e classificação funcionando!")
            else:
                print("⚠ Modelo encontrado mas classificação com problemas")
        else:
            print("⚠ Execute 'python3 main.py' para treinar o modelo")
    else:
        print("✗ Problemas encontrados. Verifique os erros acima.")
        sys.exit(1)
    
    print("="*60)


if __name__ == '__main__':
    main()
