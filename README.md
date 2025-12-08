# Sistema de Classificação de Comentários

Trabalho de Reconhecimento de Padrões - Interpretação de Comentários

## Descrição

Sistema desenvolvido para classificar comentários como positivos ou negativos usando técnicas de aprendizado de máquina. O projeto utiliza vetores de palavras pré-treinados para representar textos e diferentes algoritmos de classificação.

## Estrutura do Projeto

- `data_loader.py`: Módulo para carregar e processar os dados
- `classifier.py`: Módulo com implementação dos classificadores
- `main.py`: Script principal para treinar os modelos
- `classify_tool.py`: Ferramenta executável para classificar textos (um-a-um)
- `test_new_texts.py`: Script para testar o modelo com novos textos
- `requirements.txt`: Dependências do projeto

## Instalação

### Configuração Inicial

1. **Criar e configurar ambiente virtual (RECOMENDADO):**
```bash
bash setup.sh
```

Isso irá:
- Criar um ambiente virtual Python
- Instalar todas as dependências necessárias

2. **Ativar o ambiente virtual:**
```bash
source venv/bin/activate
```

Você verá `(venv)` no início do prompt quando o ambiente estiver ativado.

**Nota:** Se você receber erro "externally-managed-environment" ao tentar instalar pacotes, use o ambiente virtual (passo 1).

### Instalação Manual (Alternativa)

Se preferir instalar manualmente:
```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Uso

### 1. Treinar o Modelo

Execute o script principal para treinar e comparar diferentes modelos:

```bash
python main.py
```

Este script irá:
- Carregar os dados dos arquivos fornecidos
- Treinar e comparar diferentes modelos (SVM, Random Forest, Logistic Regression, Naive Bayes)
- Selecionar o melhor modelo baseado no F1-Score
- Salvar o modelo treinado em `modelo_classificador.pkl`
- Salvar o dicionário de palavras em `word_dict.pkl`

### 2. Classificar Textos (Ferramenta Executável)

#### Modo Interativo

Execute a ferramenta sem argumentos para entrar no modo interativo:

```bash
python classify_tool.py
```

Digite comentários para classificar. Digite 'sair' para encerrar.

#### Modo Não-Interativo

Passe o texto como argumento:

```bash
python classify_tool.py "Este produto é excelente!"
```

### 3. Testar com Novos Textos

Execute o script de teste para avaliar o modelo com exemplos:

```bash
python test_new_texts.py
```

## Arquivos de Dados

O projeto utiliza os seguintes arquivos de dados:

- `PALAVRASpc.txt`: Lista de palavras vetorizadas (9538 palavras)
- `WWRDpc.dat`: Vetores de palavras com 100 coordenadas (9538 vetores)
- `WTEXpc.dat`: Vetores de textos com 100 coordenadas (10400 vetores)
- `CLtx.dat`: Classificações dos textos (1 = positivo, 0 = negativo)

## Modelos Implementados

O sistema compara os seguintes algoritmos:

1. **SVM (Support Vector Machine)**: Classificador com kernel RBF
2. **Random Forest**: Ensemble de árvores de decisão
3. **Logistic Regression**: Regressão logística
4. **Naive Bayes**: Classificador probabilístico

O melhor modelo é selecionado automaticamente baseado no F1-Score.

## Métricas de Avaliação

O sistema calcula as seguintes métricas:

- **Acurácia**: Proporção de predições corretas
- **Precisão**: Proporção de predições positivas que são realmente positivas
- **Recall**: Proporção de casos positivos que foram corretamente identificados
- **F1-Score**: Média harmônica entre precisão e recall
- **Matriz de Confusão**: Tabela mostrando verdadeiros/falsos positivos/negativos

## Processamento de Textos

Para classificar um novo texto:

1. O texto é convertido para maiúsculas
2. Palavras são extraídas e limpas de pontuação
3. Para cada palavra que existe no dicionário, o vetor correspondente é recuperado
4. O vetor do texto é calculado como a média dos vetores das palavras encontradas
5. O modelo treinado classifica o vetor resultante

## Desenvolvido para

Disciplina: Inteligência Computacional Aplicada I – DS803 TADS – UFPR  
Professor: Roberto Tadeu Raittz, Dr.

