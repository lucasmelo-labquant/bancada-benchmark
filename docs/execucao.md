# Execução, armazenamento e revisão

## Chamadas de texto por API

Use `benchmark/configs/models.example.json` como modelo para preencher
`benchmark/configs/models.json`. Configure o identificador do modelo no provedor,
ative somente perfis que pretende usar e, se medir custos, registre a tarifa
vigente e sua fonte. O projeto não habilita perfis por padrão. Configure
`FIREWORKS_API_KEY`, `OPENAI_API_KEY` ou `GEMINI_API_KEY` no ambiente, nunca no Git.

```sh
python -m tcc_benchmark validate-dataset benchmark/datasets/pilot_example.json
python -m tcc_benchmark run --dataset benchmark/datasets/pilot_example.json --model meu-perfil --modes c0 --allow-draft
python -m tcc_benchmark dashboard
```

`run` faz chamadas reais. Use `--chunks` com seu corpus indexado para C1 e C2;
as referências selecionadas de C1 devem apontar para os documentos do índice.
Cada chamada recebe apenas a entrada da sua questão e condição. A saída textual
vai para `data/runs/benchmark.sqlite3`, e `export --help` mostra como exportá-la.
Esse caminho usa respostas estruturadas por API, sem a ferramenta Python.

## Protocolo com Python isolado

Os módulos `fair_execution` e `artifact_execution` preparam offline um plano
com hashes de condições, dados, referências e ambiente de execução. A entrada
tem `items` e `references`: cada item declara `question`, `case_data`,
`public_files` e `c1_reference_ids`. O arquivo de rubricas fica separado. O
Python do candidato roda em Docker Linux, sem rede ou credenciais.

```sh
python -m tcc_benchmark.fair_execution --input examples/financeiro/respostas.json --round-id exemplo-c0 --conditions C0 --providers codex
python -m tcc_benchmark.artifact_execution --input examples/financeiro/tarefas.json --round-id tarefas-c0 --conditions C0 --providers codex
```

Esses comandos apenas mostram o plano. `fair_execution` tem perfis fixados
para Codex e Fireworks, com entrega de `response.md` e a mesma ferramenta de
cálculo. `artifact_execution` usa o perfil Codex para `solution.py`,
`results.json` e `memo.md`. Os perfis do harness não são os do catálogo da API
textual. Consulte `--help` e os arquivos em `benchmark/protocols/` para os
parâmetros exatos. A interface CLI do estudo com Claude não faz parte desta
distribuição.

Uma execução real exige Docker, credenciais do provedor e um plano gerado no
ambiente definitivo. Use `python -m tcc_benchmark prepare-python`. Para Codex,
defina `TCC_CODEX_DOCKER_PROFILE=sol61` no ambiente, execute
`python -m tcc_benchmark prepare-codex` e autentique o cliente oficialmente.
Salve a saída JSON do plano em UTF-8 e, após verificá-la, passe `--plan`,
`--execute` e `--authorize-plan-sha256` com o hash do plano. Use um novo
identificador para cada rodada. Importação offline e inspeção no painel:

```sh
python -m tcc_benchmark.fair_workbench --help
python -m tcc_benchmark dashboard
```

Os adaptadores de Codex e Fireworks seguem seus respectivos limites e formatos.
Registre essas diferenças antes de interpretar a pontuação. Para usar C1/C2
em outro benchmark, forneça um acervo autorizado em `references` e preencha a
seleção de C1; C2 monta a busca sobre esse acervo. A seção financeira distribui
exemplos sem o acervo do experimento original.
