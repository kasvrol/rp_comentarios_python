# 🚀 Início Rápido

Guia rápido para começar a usar o sistema em 3 passos.

## Passo 1: Configurar Ambiente

Execute o script de configuração:
```bash
bash setup.sh
```

Isso criará um ambiente virtual e instalará todas as dependências.

## Passo 2: Ativar Ambiente Virtual

Sempre que for usar o sistema, ative o ambiente virtual:
```bash
source venv/bin/activate
```

Você verá `(venv)` no início do prompt.

## Passo 3: Treinar o Modelo

```bash
python3 main.py
```

Aguarde alguns minutos enquanto o modelo é treinado.

## Pronto! Agora você pode:

### Classificar comentários (modo interativo):
```bash
python3 classify_tool.py
```

### Classificar um comentário específico:
```bash
python3 classify_tool.py "Este produto é excelente!"
```

### Testar com exemplos:
```bash
python3 test_new_texts.py
```

---

## ⚠️ Lembrete Importante

**Sempre ative o ambiente virtual antes de executar os scripts:**
```bash
source venv/bin/activate
```

Ou use o script de ativação:
```bash
bash ativar_ambiente.sh
```

Para desativar o ambiente virtual:
```bash
deactivate
```

---

## 🐛 Problemas?

Se encontrar erros, execute o teste rápido:
```bash
python3 teste_rapido.py
```

Este script verificará se tudo está configurado corretamente.

