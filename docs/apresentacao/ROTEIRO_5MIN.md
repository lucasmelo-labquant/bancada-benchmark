# Roteiro da apresentação final

**Exposição: 4min40s.** Os 20 segundos restantes acomodam trocas de pessoa e
ajustes de ritmo. A seção de perguntas fica fora da exposição.

## Capa · 0:00–0:10

Bom dia. Nosso trabalho avalia modelos de linguagem em tarefas do mercado
financeiro brasileiro.

## 1. Benchmarks no lançamento de modelos · 0:10–0:18

Benchmark é um conjunto padronizado de testes. Desenvolvedoras e avaliadores
independentes usam esses testes para medir avanços a cada geração de modelos.

## 2. Motivação e recorte · 0:18–0:43

No mercado financeiro brasileiro, a resposta depende de regras locais de
precificação, liquidação e tributação. Quanto custa obter uma resposta que
aplique bem essas regras? Partimos da viabilidade de sistemas especialistas de
baixo custo. Para comparar as alternativas, construímos um benchmark que mede,
nos mesmos casos, o desempenho e o custo de cada perfil.

## 3. Protocolo de avaliação · 0:43–1:23

Entram na bancada as 96 questões, o modelo e a condição documental: sem
referências, com busca automática ou com trechos selecionados. A bancada chama
o modelo por API ou por linha de comando. Para cada questão, abre um contexto
novo e disponibiliza Python isolado para os cálculos. As respostas e os arquivos
seguem para a correção; gabarito e rubrica entram só nessa etapa. A nota de cada
questão é a fração de critérios atendidos. A média dessas notas é o resultado
do perfil naquela condição.

## 4. Tarefa: atribuição de PnL de uma debênture · 1:23–2:04

Neste caso, a mesa fornece os fluxos de uma debênture amortizante, a posição e
as curvas do início e do fim do dia. Pede para reconstruir os preços e explicar o
resultado. O código vem acompanhado dos valores e da memória de cálculo, que
mostra como foram obtidos. A expansão na tela é do gabarito. Os primeiros termos
medem a sensibilidade a juros e spread; o termo misto mede a interação entre os
dois movimentos. Na correção, conferimos se o código reproduz os valores, se as
parcelas explicam a variação do patrimônio e quanto a aproximação difere de
recalcular diretamente o preço do título.

## 5. Desempenho por condição · 2:04–2:42

Cada linha mostra o mesmo perfil nas três condições, sempre nas mesmas 96
questões. Os trechos selecionados produziram a maior média para os seis perfis:
cerca de cinco pontos acima da condição sem referências, contra pouco mais de um
com a busca. A seleção ajudou principalmente em questões aplicadas, com ganhos
maiores em obrigações, tributação e precificação. As coleções também diferem,
então comparamos as duas formas de fornecer referências tal como foram usadas.

## 6. Custo e desempenho por condição · 2:42–3:33

No eixo horizontal está o custo por questão; no vertical, a nota média. Cada
linha liga as três condições do mesmo perfil: sem referências, busca automática
e trechos selecionados. Repare no DeepSeek: com os trechos selecionados, a nota
subiu e o custo ficou menor do que com a busca automática. O Sol ficou próximo
do teto nas três condições. Entre os modelos testados na Fireworks, o GLM foi
o mais barato e o DeepSeek obteve as melhores notas.

Esses custos são de inferência. Para GPT e Claude, usamos o equivalente de API,
não o que foi pago na assinatura. Para Opus e Sonnet, os custos com referências
foram projetados a partir do consumo registrado em C0.

## 7. Exemplo de impacto: tributação em debêntures · 3:33–4:03

Duas debêntures financiam infraestrutura, mas só uma tem alíquota zero para o
investidor. Na outra, era preciso reter 1.750 reais. Sem referências, quatro
modelos indicaram menos imposto do que o devido; dois indicaram zero. Se essas
instruções fossem seguidas, o investidor receberia a mais e o imposto ficaria
sub-recolhido. Com referências, os seis acertaram a retenção nas duas condições.
O erro estava na escolha da regra, não na multiplicação.

## 8. Contribuições e conclusões · 4:03–4:40

Quando a equipe conhece a regra aplicável, vale fornecer o trecho junto dos dados
do caso. Na escolha do modelo, o custo precisa ser avaliado junto com o risco da
operação. Para consultas simples, vale testar um perfil mais barato. Numa decisão
que movimenta caixa, é preciso conferir a regra e refazer a conta. A bancada é uma
contribuição reutilizável do projeto: podemos trocar os casos, os modelos e os
critérios e aplicar o mesmo protocolo em outro domínio.

## Perguntas da banca

**Os modelos da abertura foram testados neste trabalho?** Os recortes mostram
como avaliações de capacidade geral e desempenho em tarefas específicas aparecem
em anúncios oficiais. A bancada final testou os seis perfis listados nos
resultados, com o corpus e as condições do TCC. Veja o
[anúncio da OpenAI](https://openai.com/index/introducing-gpt-6-2-astra-sol/),
[da Anthropic](https://www.anthropic.com/claude-fable-and-mythos-5-2) e
[da Google DeepMind](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-neon/).
[Artificial Analysis](https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index)
e [Arena](https://arena.ai/leaderboard) publicam avaliações externas.

**O que o Sol sabia em C0?** O teste mede a resolução com os dados do caso e
Python, sem referências externas. Os dossiês incluem os termos próprios de cada
contrato. O desenho não separa o que o modelo aprendeu no treinamento daquilo
que inferiu a partir do caso.

**O que muda de C1 para C2?** Em C1 a bancada entrega passagens selecionadas
para a questão, incluindo notas de referência preparadas para alguns casos. Em
C2 uma busca BM25 ranqueia trechos da coleção de atos oficiais. A lista fica fixa
para todos os perfis no mesmo caso. Para medir isoladamente o recuperador, seria
preciso usar o mesmo acervo nas duas condições e controlar o volume de texto.

**Como Python e os canais de acesso entram na comparação?** A bancada expõe
Python em ambiente isolado por tentativa. O código pode auxiliar a resolução e,
nas tarefas com arquivos, faz parte da entrega. Os registros permitem inspecionar
a resposta e os artefatos. Modelos acessados por API e por CLI têm configurações
de execução próprias; comparamos os perfis completos, não apenas os pesos do
modelo. O protocolo mantém iguais os insumos por condição e a regra de correção.
O esforço `medium` de DeepSeek e GLM na legenda é o inicial; nas retentativas
documentadas, o limite de raciocínio por chamada foi ajustado.

**Como a nota foi calculada?** Cada questão tem critérios binários e recebe a
proporção atendida. As questões têm o mesmo peso na média. Uma entrega é
integral quando atende a todos os critérios aplicáveis. A primeira avaliação
assistida por IA usou a questão, o gabarito e a entrega. A primeira releitura cega
cobriu todas as entregas; a segunda, discordâncias e uma amostra das concordâncias.
O mesmo avaliador foi usado em dois níveis de esforço nas releituras. A revisão
humana interna examinou todas as discordâncias identificadas, com os mesmos
critérios. O relatório explicita a sensibilidade dos critérios indeterminados.

**Por que usar equivalentes de API?** Para GPT e para Claude em C0, o consumo
registrado foi convertido pela tarifa de API sem desconto de cache de leitura.
Opus e Sonnet em C1 e C2 usam as projeções do relatório. DeepSeek e GLM usam o
consumo e as tarifas da Fireworks nas rodadas. O custo por questão divide o
total por 96. O custo por entrega integral, apresentado no relatório, divide
pelo número de entregas que cumpriram todos os critérios. Curadoria e revisão
operacional ficam fora desses valores.

**Os resultados valem para qualquer rotina financeira?** A amostra cobre sete
competências, sem reproduzir a frequência de demandas de uma empresa. Houve uma
entrega considerada por perfil, questão e condição. Perfis acima de 98%, como o
Sol, exigem casos inéditos e mais discriminativos para separar ganhos pequenos.
Em produção, a relevância e a consequência de cada erro importam junto com a média.

**Por que a tributação das duas emissões difere?** A emissão incentivada
(Lei 12.431/2011, art. 2º) tem alíquota zero na fonte para a pessoa física do
caso. Na debênture de infraestrutura (Lei 14.801/2024, arts. 2º e 3º), a
retenção segue a tabela de renda fixa: 540 dias correspondem a 17,5% (Lei
11.033/2004, art. 1º, III). Os enquadramentos estavam comprovados no dossiê.
O teste pedia a instrução de retenção no pagamento, não uma recomendação fiscal
geral. O resultado das duas condições com documentos vale para essa questão.
