# Guia Passo a Passo - Verificação do Sistema

Este guia irá ajudá-lo a verificar se o sistema está funcionando corretamente.

## Pré-requisitos

### Passo 0: Verificar arquivos de dados

Certifique-se de que os seguintes arquivos estão na pasta do projeto:
- ✅ `PALAVRASpc.txt`
- ✅ `WWRDpc.dat`
- ✅ `WTEXpc.dat`
- ✅ `CLtx.dat`

**Comando para verificar:**
```bash
ls -la *.txt *.dat
```

---

## Passo 1: Configurar Ambiente Virtual

⚠️ **IMPORTANTE:** Se você receber erro "externally-managed-environment" ao instalar pacotes, use um ambiente virtual.

### 1.1 Verificar Python instalado
```bash
python3 --version
```
Deve mostrar Python 3.7 ou superior.

### 1.2 Criar e configurar ambiente virtual (RECOMENDADO)

**Opção A: Usar script automático (mais fácil)**
```bash
bash setup.sh
```

**Opção B: Configuração manual**
```bash
# Criar ambiente virtual
python3 -m venv venv

# Ativar ambiente virtual
source venv/bin/activate

# Atualizar pip
pip install --upgrade pip

# Instalar dependências
pip install -r requirements.txt
```

**Resultado esperado:** 
- Pasta `venv/` criada
- Ambiente virtual ativado (você verá `(venv)` no início do prompt)
- numpy, scikit-learn e joblib instalados sem erros

**⚠️ IMPORTANTE:** Sempre ative o ambiente virtual antes de executar os scripts:
```bash
source venv/bin/activate
```

Ou use o script de ativação:
```bash
bash ativar_ambiente.sh
```

**Verificar instalação:**
```bash
python3 -c "import numpy; import sklearn; import joblib; print('Todas as dependências instaladas!')"
```

---

## Passo 2: Verificar Carregamento de Dados

### 2.1 Testar carregamento básico
Crie um arquivo de teste temporário:

```bash
python3 << EOF
from data_loader import load_words, load_word_vectors, load_text_vectors, load_labels

print("Carregando palavras...")
words = load_words('PALAVRASpc.txt')
print(f"✓ {len(words)} palavras carregadas")

print("Carregando vetores de palavras...")
word_vectors = load_word_vectors('WWRDpc.dat')
print(f"✓ {word_vectors.shape} vetores de palavras carregados")

print("Carregando vetores de textos...")
text_vectors = load_text_vectors('WTEXpc.dat')
print(f"✓ {text_vectors.shape} vetores de textos carregados")

print("Carregando classificações...")
labels = load_labels('CLtx.dat')
print(f"✓ {len(labels)} classificações carregadas")
print(f"  - Positivos: {sum(labels == 1)}")
print(f"  - Negativos: {sum(labels == 0)}")

print("\n✅ Todos os dados foram carregados com sucesso!")
EOF
```

**Resultado esperado:**
- 9538 palavras
- (9538, 100) vetores de palavras
- (10400, 100) vetores de textos
- 10400 classificações

---

## Passo 3: Treinar o Modelo

### 3.1 Executar treinamento

**Certifique-se de que o ambiente virtual está ativado:**
```bash
source venv/bin/activate  # Se ainda não estiver ativado
```

```bash
python3 main.py
```

**O que deve acontecer:**
1. Carregamento dos dados (mostra estatísticas)
2. Comparação de 4 modelos (SVM, Random Forest, Logistic, Naive Bayes)
3. Para cada modelo, mostra:
   - Acurácia
   - Precisão
   - Recall
   - F1-Score
   - Matriz de Confusão
4. Seleção do melhor modelo
5. Salvamento do modelo em `modelo_classificador.pkl`
6. Salvamento do dicionário em `word_dict.pkl`

**Tempo estimado:** 1-5 minutos (dependendo do hardware)

**Resultado esperado:**
- Arquivos criados: `modelo_classificador.pkl` e `word_dict.pkl`
- Mensagem: "Treinamento concluído!"

**Verificar arquivos criados:**
```bash
ls -lh modelo_classificador.pkl word_dict.pkl
```

---

## Passo 4: Testar Classificação de Textos Novos

### 4.1 Teste automático com exemplos

**Certifique-se de que o ambiente virtual está ativado:**
```bash
source venv/bin/activate  # Se ainda não estiver ativado
```

```bash
python3 test_new_texts.py
```

**Resultado esperado:**
- Testa 5 textos positivos
- Testa 5 textos negativos
- Mostra resultado e confiança para cada um
- Mostra resumo com acurácia geral

**Verificar:**
- A maioria dos textos deve ser classificada corretamente
- Textos positivos devem ter alta probabilidade de serem positivos
- Textos negativos devem ter alta probabilidade de serem negativos

---

## Passo 5: Testar Ferramenta Interativa

### 5.1 Modo interativo

**Certifique-se de que o ambiente virtual está ativado:**
```bash
source venv/bin/activate  # Se ainda não estiver ativado
```

```bash
python3 classify_tool.py
```

**Teste os seguintes comentários:**

**Comentários positivos (devem retornar POSITIVO):**
```
Excelente produto, muito satisfeito
Ótima qualidade, recomendo
Produto incrível, superou expectativas
```

**Comentários negativos (devem retornar NEGATIVO):**
```
Produto ruim, não recomendo
Qualidade péssima, decepcionado
Muito caro para o que oferece
```

**Para sair:**
```
sair
```

**Resultado esperado:**
- Cada comentário deve ser classificado
- Mostra probabilidade de positivo e negativo
- Permite classificar múltiplos textos

---

## Passo 6: Testar Modo Não-Interativo

### 6.1 Classificar texto via linha de comando
```bash
python3 classify_tool.py "Este produto é excelente, recomendo muito!"
```

**Resultado esperado:**
```
Resultado: POSITIVO (Confiança: XX.XX%)
```

**Teste com texto negativo:**
```bash
python3 classify_tool.py "Produto ruim, não vale a pena"
```

**Resultado esperado:**
```
Resultado: NEGATIVO (Confiança: XX.XX%)
```

---

## Passo 7: Verificação Final - Checklist

Marque cada item conforme verificar:

- [ ] Dependências instaladas sem erros
- [ ] Dados carregados corretamente (9538 palavras, 10400 textos)
- [ ] Modelo treinado com sucesso
- [ ] Arquivos `modelo_classificador.pkl` e `word_dict.pkl` criados
- [ ] Teste automático (`test_new_texts.py`) funciona
- [ ] Ferramenta interativa (`classify_tool.py`) funciona
- [ ] Modo não-interativo funciona
- [ ] Textos positivos são classificados como POSITIVO
- [ ] Textos negativos são classificados como NEGATIVO

---

## Solução de Problemas

### Erro: "Modelo não encontrado"
**Solução:** Execute `python3 main.py` primeiro para treinar o modelo.

### Erro: "FileNotFoundError" ao carregar dados
**Solução:** Verifique se os arquivos `.txt` e `.dat` estão na mesma pasta.

### Erro: "ModuleNotFoundError"
**Solução:** 
1. Ative o ambiente virtual: `source venv/bin/activate`
2. Se o ambiente não existir, execute: `bash setup.sh`
3. Verifique se está com o ambiente ativado (deve aparecer `(venv)` no prompt)

### Erro: "externally-managed-environment"
**Solução:** Use ambiente virtual:
```bash
bash setup.sh
source venv/bin/activate
```

### Acurácia muito baixa nos testes
**Possíveis causas:**
- Palavras dos textos de teste não estão no dicionário
- Modelo pode precisar de ajustes de hiperparâmetros
- Verifique se o modelo foi treinado corretamente

### Textos retornam sempre a mesma classificação
**Solução:** Verifique se o texto contém palavras que existem no dicionário. Palavras desconhecidas são ignoradas.

---

## Teste Rápido (1 minuto)

Se quiser um teste rápido, execute apenas:

```bash
# 1. Configurar ambiente virtual (primeira vez apenas)
bash setup.sh

# 2. Ativar ambiente virtual
source venv/bin/activate

# 3. Treinar modelo
python3 main.py

# 4. Testar classificação
python3 classify_tool.py "Produto excelente!"
```

Se esses comandos funcionarem, o sistema está operacional! 🎉

**Nota:** Sempre ative o ambiente virtual (`source venv/bin/activate`) antes de executar os scripts Python.

