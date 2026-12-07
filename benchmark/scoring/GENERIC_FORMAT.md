# Contrato genérico de pontuação offline 1.0

Este contrato não congela política financeira nem valida profissionalmente um corpus.
`score_experiment(bundle: dict) -> dict` calcula resultados; `prepare_reviews(bundle: dict) -> dict`
produz formulários pendentes, sem notas e sem alterar a entrada. Não há rede, SQLite ou judge.

## Bundle

Campos de topo obrigatórios: `format_version: "1.0"`, `purpose: "experiment"` ou
`"synthetic_example"`, `protocol`, `items`, `responses`, `reviews` e `cost_ledger`.
Campos desconhecidos são rejeitados. IDs/textos descritivos não podem ser vazios.

`protocol` contém `protocol_id`, `version`, `models: [id]`, `conditions: [id]`,
`repetitions: inteiro positivo`, `label_dimensions: {dimensão: [rótulos]}`,
`allow_criterion_weights: boolean`, `cost_series: [{currency, scope}]` e
`item_manifest: [{item_id, version, item_sha256, rubric_sha256}]`.
O manifesto não vazio vincula **exatamente** todos os itens e suas identidades: remoção,
adição, mudança de versão, enunciado, rótulos ou rubrica exige manifesto e hash do protocolo
novos. O motor rejeita divergências, sem reconstruir silenciosamente o universo.
Listas de IDs/rótulos/séries não admitem duplicatas. Moeda é código de três letras maiúsculas;
`scope` nomeia exatamente o que o ledger inclui, por exemplo `generation`.
O universo é o produto de modelos, condições, itens e repetições de **1** até `repetitions`.
Respostas ausentes não desaparecem: recebem slot explícito `missing` na saída.

Cada item contém `item_id`, `version`, `prompt`, `labels: {dimensão: rótulo}` e
`rubric: {version, criteria, critical_errors}`. Cada dimensão declarada tem exatamente um
rótulo por item, pertencente ao vocabulário do protocolo. Rótulos podem representar competência,
tipo, dificuldade ou outra classificação; nenhum nome de dimensão é especial.

Cada critério contém `criterion_id`, `description`, `anchors: {met, not_met}` e,
opcionalmente, `anchors.partial` e `weight`. Âncoras são descrições específicas e observáveis
daquele critério, não apenas nomes de estados. O motor exige textos não vazios, mas sua
suficiência semântica exige revisão humana. `weight` é string decimal positiva e finita;
quando ausente vale `"1"`. Pesos explícitos só são permitidos se
`allow_criterion_weights` for verdadeiro. Critérios de erro crítico, se houver, são
`critical_errors: [{error_id, description}]`, com IDs únicos.

## Hashes e Vinculação

`canonical_sha256(value)` usa JSON UTF-8, chaves ordenadas, `ensure_ascii=False`,
separadores `,`/`:`, sem normalização de espaços, Unicode ou quebras de linha e sem NaN.
`text_sha256(text)` usa diretamente os bytes UTF-8 do texto, sem normalização.
Os hashes são hexadecimais SHA-256 em minúsculas.

- `protocol_sha256`: hash do dicionário `protocol` exatamente fornecido.
- `item_sha256`: hash de `{item_id, version, prompt, labels}`, sem a rubrica.
- `rubric_sha256`: hash do dicionário `rubric` exatamente fornecido, incluindo a omissão
  ou presença de peso/âncora opcionais. Acrescentar um default muda a identidade.

`build_item_manifest(items)` é helper público puro para o autor montar explicitamente o
manifesto **antes** de calcular o hash do protocolo ou coletar respostas. Hashes de item e
rubrica não incluem protocolo: não há ciclo. O helper não altera nem repara bundles; usar
um manifesto novo não autoriza reaproveitar revisões/respostas vinculadas ao protocolo antigo.

Cada resposta contém `response_id`, `model_id`, `condition_id`, `repetition`,
`binding: {protocol_sha256, item_id, item_version, item_sha256, rubric_sha256}`,
`status: "success" | "api_error"`, `text`, `response_sha256` e `error`.
Em sucesso, `text` é string, inclusive vazia, o hash deve corresponder e `error` é null.
Em falha, texto/hash são null e `error` é mensagem não vazia. IDs, slots e vínculos
incompatíveis são rejeitados; falhas não recebem julgamento de conteúdo.

Cada revisão contém `review_id`, `kind: "human" | "llm_proposal" | "synthetic"`,
`response_id`, `response_sha256`, o mesmo `binding`, `decisions`,
`critical_errors_checked: boolean` e `critical_errors`.
Há no máximo uma revisão ativa por resposta; histórico/versionamento externo não é mesclado.
`synthetic` só é permitido em `purpose: "synthetic_example"` e nunca recebe selo humano.
`human` é declaração de proveniência do responsável pelo bundle, não prova de identidade.
Uma proposta de LLM só se torna revisão humana mediante substituição explícita por uma
revisão `human` com decisões e evidências confirmadas. O motor não executa essa confirmação.

Decisões contêm `criterion_id`, `state: met | partial | not_met | pending | undetermined`,
`anchor`, `reviewer`, `rationale` e `excerpt`. Em decisão resolvida, `anchor` é o próprio
estado e precisa existir na rubrica. `partial` sem âncora própria é inválido.
Revisor, justificativa e trecho literal da resposta são obrigatórios para decisões resolvidas
e `undetermined`. `pending` pode ter esses três campos todos null; se preenchidos,
devem estar completos. `anchor` é null em estados não resolvidos.
Trecho vazio só é evidência admissível para resposta vazia. Página/documento coincidente,
isoladamente, não comprova correção semântica; não há flag automática `verified_correct`.

Erros críticos revisados têm `error_id`, `reviewer`, `rationale`, `excerpt`, vinculados
à lista de erros da rubrica e ao texto da resposta. Registrá-los não zera créditos de outros
critérios, mas impede `fully_correct: true`. A ausência de erro só pode sustentar esse rótulo
quando `critical_errors_checked` é verdadeiro. Propostas não confirmadas não pontuam.

## Cálculo e Saída

Met/partial/not_met valem 1/0,5/0. Essa é uma resolução convencional proposta, não um peso
estimado pela literatura. Cada resposta é a soma ponderada dividida pela soma dos pesos.
Pending, undetermined, critério ausente e proposta não confirmada permanecem em [0,1]:
`quality.score` é null e `quality.lower`/`upper` propagam limites, sem convertê-los em zero.
Falha de API e ausência também são conteúdo não medido em [0,1], com contagens próprias.

Repetições são primeiro promediadas dentro de cada item. A qualidade de grupo e a global
de cada célula modelo/condição são médias uniformes dos itens, nunca de critérios ou só
das respostas disponíveis. O mesmo algoritmo vale para 2, 96 ou outro número de itens.
`macro_by_dimension` é complemento de pesos iguais entre grupos não vazios, não o padrão.
Grupos vazios declarados permanecem identificáveis, sem média inventada.

Saída: `format_version`, `purpose`, `protocol_sha256`, `default_aggregation: "uniform_item"`
e `cells`. Cada célula contém `model_id`, `condition_id`, `responses` (slots previstos),
`items` (médias por item), `quality`, `groups`, `macro_by_dimension`, `coverage` e `costs`.
Grupos contêm `dimension`, `label`, `item_ids`, `quality` e `costs` do mesmo subconjunto.
Cada slot conserva `binding`, `response_sha256` e `review_id` para ligação auditável ao
bundle, além de autoridade da revisão, critérios pendentes, triagem/erros críticos e
`fully_correct`. As decisões e seus trechos permanecem no bundle vinculado; os hashes
detectam incompatibilidade, não autenticam a identidade civil de um revisor.
Scores/limites são números JSON em [0,1]; valor final só existe se todas as parcelas
necessárias estiverem resolvidas. Cálculo interno usa Decimal, apresentação numérica de scores
usa float; o ledger e suas razões monetárias usam strings decimais.

## Custos Separados

`cost_ledger` contém `{response_id, currency, scope, amount}`, no máximo uma entrada por
resposta/série. `amount` é string decimal não negativa e finita ou null (desconhecido).
Falta de entrada também é desconhecida, nunca zero. Séries não declaradas são rejeitadas.
USD e BRL, ou escopos diferentes, nunca são somados nem convertidos automaticamente.

Para cada série/subconjunto, `costs` informa `observed_cost`, `total_cost`,
`expected_responses`, `costed_responses`, `cost_coverage`, `fully_correct_responses`,
`cost_per_response_total`, `cost_per_fully_correct_response` e `unavailable_reasons`.
O subtotal observado não é estimativa de custo completo. O custo total e a média por tentativa
planejada só ficam disponíveis com todas as tentativas presentes e custos conhecidos.
Uma falha de API registrada é tentativa observada e pode ter custo; ausência não é tentativa
inventada. Falhas são separadas de nota de conteúdo, mas nunca contam como resposta correta.

Custo por resposta integralmente correta exige o mesmo universo de tentativas no numerador,
custos completos e todas as respostas de sucesso corrigidas com triagem de erros críticos
concluída. Requer todos os critérios met e nenhum erro crítico confirmado. Divide o total
pelo **número dessas respostas**, não pelo score global, macropercentual ou soma de créditos.
Se não houver resposta integralmente correta, a razão é null, não zero ou infinito.
Nenhum custo entra no cálculo de qualidade, pesos, cobertura de revisão ou dificuldade.

## Formulários e Exemplo

`prepare_reviews` devolve `format_version`, `protocol_sha256`, `identities` (vínculos dos itens)
e `review_templates`, um formulário pendente por resposta de sucesso. Não sobrescreve revisões
existentes; cabe ao chamador selecionar/substituir explicitamente, sem fundir revisões ativas.
Os formulários têm estados pending, metadados null, triagem crítica false e nenhum julgamento.

`examples/toy_bundle.json` é exemplo executável de biblioteca escolar, com duas questões e
revisões **sintéticas** rotuladas, não revisão humana real nem validação de corpus financeiro.
O motor não lê arquivos, chama serviços ou decide acertos a partir do texto.
