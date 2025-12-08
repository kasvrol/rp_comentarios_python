#!/bin/bash
# Script para configurar o ambiente virtual e instalar dependências

echo "=========================================="
echo "Configuração do Ambiente Virtual"
echo "=========================================="

# Criar ambiente virtual
echo "1. Criando ambiente virtual..."
python3 -m venv venv

# Ativar ambiente virtual
echo "2. Ativando ambiente virtual..."
source venv/bin/activate

# Atualizar pip
echo "3. Atualizando pip..."
pip install --upgrade pip

# Instalar dependências
echo "4. Instalando dependências..."
pip install -r requirements.txt

echo ""
echo "=========================================="
echo "Configuração concluída!"
echo "=========================================="
echo ""
echo "Para usar o ambiente virtual:"
echo "  source venv/bin/activate"
echo ""
echo "Para desativar:"
echo "  deactivate"
echo ""

