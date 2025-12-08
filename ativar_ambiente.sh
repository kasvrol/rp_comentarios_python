#!/bin/bash
# Script para ativar o ambiente virtual

if [ ! -d "venv" ]; then
    echo "Ambiente virtual não encontrado!"
    echo "Execute primeiro: bash setup.sh"
    exit 1
fi

source venv/bin/activate
echo "Ambiente virtual ativado!"
echo "Agora você pode executar os scripts Python."
echo ""
echo "Para desativar, digite: deactivate"

