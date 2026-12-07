# Bancada de benchmarks para modelos de linguagem

Infraestrutura desenvolvida como parte de um trabalho de conclusão de curso na
Escola Politécnica da USP. A bancada separa os dados da tarefa, as referências
fornecidas ao modelo, a execução e a correção. As tentativas registram insumos,
entregas e consumo disponível; custos e pontuação são resultados separados.

## Experimente sem credenciais

Na raiz do clone, com Python 3.11 ou mais recente (Python 3.13 no ambiente
verificado):

```sh
python -m pip install -e .
python workbench/examples/oficina/demo.py --output demo-oficina
python -m tcc_benchmark scoring validate demo-oficina/correcao.json
```

O exemplo usa duas perguntas fictícias de oficina e respostas simuladas. Roda
sem API, Docker ou rede após instalar as dependências. São seis tentativas, com
**1 de 2** respostas integrais sem referências e **2 de 2** em cada condição
com referências. Os arquivos `tentativas.json`, `correcao.json` e `resultado.json`
permitem inspecionar as entradas, a evidência da correção e os agregados.

## Monte seu benchmark

1. Defina perguntas e tarefas, dados que o candidato sempre recebe e referências
   que podem ser fornecidas. Mantenha gabaritos em arquivos separados.
2. Configure as condições. Em **C0** não são fornecidas referências externas;
   **C1** envia passagens selecionadas; **C2** usa recuperação automática. Os
   dados da tarefa permanecem iguais nas três condições.
3. Escolha o [modo de execução](docs/execucao.md): chamadas de texto por API ou
   um protocolo com Python isolado, entradas registradas e entrega de arquivos.
4. Use o [contrato de revisão e pontuação](benchmark/scoring/GENERIC_FORMAT.md)
   para vincular as decisões a cada resposta. O comando `scoring --help` lista
   a preparação de formulários, a validação e a consolidação offline.

O painel local abre com `python -m tcc_benchmark dashboard`. Ele lê um banco
de execuções textuais e permite inspecionar tentativas com ferramentas após a
importação dos seus registros. Para verificar o código, instale `-e ".[dev]"`
e rode `python -m pytest`.

## Aplicação ao mercado financeiro brasileiro

- [Corpus financeiro](examples/financeiro/README.md): os 96 enunciados, dados
  sintéticos e critérios, organizados como exemplo de uso da bancada.
- [Relatório final](docs/relatorio/main.pdf) e [apresentação final](docs/apresentacao/apresentacao_final.pdf),
  com seus projetos LaTeX e [instruções de compilação](docs/README.md).

Os exemplos permitem testar o fluxo e executar novas rodadas. As respostas
históricas, os registros completos de correção e o acervo documental das rodadas
C1 e C2 do estudo não fazem parte desta distribuição. Os números do relatório
descrevem o experimento realizado, não as execuções do exemplo.

Autores do TCC: Eric Kouki Yamauchi, José Vitor Feitosa de Andrade e Lucas Melo
Rocha. Orientação: Prof. Dr. Felipe Miguel Pait.
