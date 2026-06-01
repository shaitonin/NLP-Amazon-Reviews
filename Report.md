## 1. Introdução e Definição do Problema

O crescimento do comércio eletrônico gerou um volume massivo de texto não estruturado na forma de avaliações de consumidores. Cada review contém opiniões, preferências, reclamações e recomendações que, se analisadas em escala, oferecem valor significativo tanto para empresas como para pesquisadores em PLN.

Este projeto desenvolve um pipeline completo de Processamento de Linguagem Natural sobre avaliações de produtos da Amazon, com dois objetivos centrais:

1. **Classificação de sentimento e categorias**: determinar automaticamente a polaridade de uma review (positiva, negativa, neutra) e identificar a categoria de produto a que pertence, com base apenas no texto.
2. **Extração de conhecimento**: identificar entidades nomeadas relevantes (marcas, ingredientes, especificações técnicas), modelar tópicos latentes e construir um grafo de conhecimento que relacione entidades e conceitos presentes no corpus.

A escolha de duas categorias contrastantes — **Beauty** e **Electronics** — é deliberada: os dois domínios diferem no vocabulário, no tipo de entidades nomeadas, na extensão das reviews e na distribuição de sentimentos, tornando o problema de classificação mais rico e a comparação entre domínios analiticamente relevante.

---

## 2. Corpus

### 2.1 Descrição e Origem

O corpus utilizado é o **Amazon US Customer Reviews Dataset**, disponibilizado publicamente na plataforma Kaggle:

> **Fonte:** [kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset](https://www.kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset/data)  
> **Licença:** Disponível para uso acadêmico e de pesquisa.

O dataset é uma coleção de avaliações de clientes da Amazon.com nos Estados Unidos, cobrindo dezenas de categorias de produtos. Cada entrada corresponde a uma review individual e inclui o texto da avaliação, uma classificação numérica de 1 a 5 estrelas, metadados do produto e informações sobre a utilidade da review.

Para este projeto foram selecionadas duas categorias:

| Categoria | Arquivo | Tamanho | Reviews (dataset completo) |
|---|---|---|---|
| Beauty | `amazon_reviews_us_Beauty_v1_00.tsv` | ≈ 2 GB | 5.115.666 |
| Electronics | `amazon_reviews_us_Electronics_v1_00.tsv` | ≈ 1,7 GB | 3.093.869 |

Por razões de viabilidade computacional, foram selecionadas **100.000 reviews por categoria** (20.000 por estrela), utilizando **amostragem estratificada por `star_rating`** com reservoir sampling.

#### Critérios de validação

Antes de entrar na amostra, cada linha passa por três filtros aplicados durante a leitura:

- Comprimento mínimo de **200 caracteres** após remoção de tags HTML — garante texto suficiente para análise linguística
- `star_rating` entre **1 e 5** — exclui registros corrompidos ou mal formatados
- Presença de **pelo menos um caractere alfabético** — exclui linhas compostas apenas por números, símbolos ou marcação

O número de linhas válidas por classe, verificado sobre o dataset completo, foi:

| Estrelas | Beauty | Electronics |
|:---:|---:|---:|
| 1★ | 203.521 | 193.202 |
| 2★ | 122.378 | 112.095 |
| 3★ | 173.583 | 139.408 |
| 4★ | 320.138 | 293.246 |
| 5★ | 1.145.553 | 743.093 |

Todas as classes possuem volume muito superior às 20.000 amostras necessárias, tornando a estratificação viável sem comprometer a aleatoriedade.

#### Estratégia de amostragem

A amostragem estratificada foi implementada com **reservoir sampling independente por classe** (Algorithm R), em passagem única sobre o arquivo — o dataset completo nunca é carregado na memória. A cada linha válida processada, ela entra no reservoir da sua classe com probabilidade decrescente, garantindo que ao final cada uma das 20.000 posições seja ocupada por uma linha escolhida uniformemente dentre todas as válidas daquela classe. A reprodutibilidade é garantida por um seed fixo (`random.Random(42)`) isolado do restante do notebook.

O resultado é uma amostra **balanceada, aleatória e reproduzível**, com pico de uso de memória de aproximadamente 400 MB — adequado para execução no Colab gratuito.

**Por que balancear e não amostrar proporcionalmente?** O dataset original tem cerca de 55–60% de reviews com 5 estrelas. Amostrar na mesma proporção faria com que os classificadores aprendessem a prever quase sempre a classe majoritária, inflando a accuracy mas escondendo o desempenho real nas classes com menos exemplos (1 a 3 estrelas). Com 20 000 reviews por estrela, cada classe contribui igualmente para o treinamento e a avaliação por classe (precision, recall, F1) reflete o desempenho real do modelo.

### 2.2 Justificativa da Escolha

As avaliações de consumidores são um dos fenômenos linguísticos mais estudados em PLN aplicado. Diferentemente de corpora jornalísticos ou acadêmicos, as reviews capturam linguagem espontânea, subjetiva e orientada para a opinião — precisamente o tipo de texto onde técnicas como análise de sentimento, modelagem de tópicos e NER demonstram maior utilidade prática e maior desafio técnico.

A escolha do Amazon US Customer Reviews se baseia em quatro argumentos objetivos:

**Supervisão natural sem custo de anotação.** A coluna `star_rating` funciona como proxy quantitativo do sentimento expresso no texto, obtida diretamente do comportamento real do usuário. Isto permite treinar e avaliar classificadores supervisionados sem recorrer a anotação manual, cujo custo e subjetividade introduziriam viés adicional.

**Escala e representatividade estatística.** Com mais de 8 milhões de reviews apenas nas duas categorias selecionadas, o dataset oferece volume suficiente para que amostras de 100 000 documentos por categoria sejam estatisticamente representativas da distribuição real de opiniões, sem risco de overfitting às particularidades de um subconjunto pequeno.

**Contraste linguístico entre domínios.** Beauty e Electronics pertencem a domínios com vocabulários especializados distintos, padrões retóricos diferentes e tipos de entidades nomeadas contrastantes: Beauty opera com ingredientes, texturas e efeitos dermatológicos; Electronics com especificações técnicas, modelos e compatibilidades de hardware. Este contraste torna o pipeline mais desafiante e os resultados mais informativos do que se os dois domínios fossem linguisticamente próximos.

**Uso estabelecido na literatura.** O Amazon Customer Reviews dataset é referência em estudos de análise de sentimento em larga escala. O seu uso permite que os resultados obtidos neste projeto sejam contextualizados e comparados com benchmarks existentes.

### 2.3 Estrutura do Dataset

Cada linha do dataset corresponde a uma review e contém as seguintes colunas usadas neste projeto:

| Coluna | Tipo | Descrição |
|---|---|---|
| `review_id` | string | Identificador único da review |
| `product_id` | string | Identificador do produto |
| `product_title` | string | Nome do produto |
| `product_category` | string | Categoria (Beauty / Electronics) |
| `star_rating` | int (1–5) | Classificação atribuída pelo cliente |
| `helpful_votes` | int | Número de votos de "útil" |
| `total_votes` | int | Total de votos recebidos |
| `verified_purchase` | Y/N | Indica se a compra foi verificada |
| `review_headline` | string | Título da review |
| `review_body` | string | Texto completo da review *(variável alvo para NLP)* |
| `review_date` | date | Data de publicação |

### 2.4 Análise Exploratória da Amostra

A análise exploratória foi conduzida sobre a amostra final de 200.000 reviews. Os principais achados estão documentados em detalhe no arquivo `EDA.md`; os pontos mais relevantes para o pipeline são resumidos abaixo.

**Qualidade dos dados.** O corpus não apresenta duplicatas (`review_id` único em 100% dos registros) e os valores nulos são negligenciáveis — apenas 1 ocorrência em `product_title` e 5 em `review_headline`. As colunas centrais para NLP (`review_body`, `star_rating`, `product_category`) estão completas.

**Comprimento das reviews.** Electronics produz reviews consideravelmente mais longas: mediana de 84 palavras contra 71 em Beauty, com cauda máxima de 7.740 vs. 4.098 palavras. Em ambas as categorias a distribuição é assimétrica à direita — a mediana é mais representativa do comprimento típico do que a média. O comprimento varia pouco entre classes de rating, embora reviews de 2 e 3 estrelas em Electronics sejam ligeiramente mais extensas, possivelmente porque opiniões mistas exigem mais texto para ser justificadas.

**Distribuição temporal.** As reviews cobrem o período de julho de 1999 a agosto de 2015, com cerca de 65% da amostra concentrado nos anos 2012–2015. Dados anteriores a 2007 representam menos de 5% do corpus. Isso significa que o vocabulário e os produtos refletidos no corpus são predominantemente da primeira metade da década de 2010.

**Compras verificadas.** Aproximadamente 73% das reviews correspondem a compras verificadas pela Amazon (72,4% em Beauty e 73,6% em Electronics), indicando alto grau de credibilidade das avaliações.

**Utilidade das reviews.** Cerca de 61% das reviews receberam pelo menos um voto de "helpful". Reviews de 1 estrela apresentam o maior helpful ratio médio (0,51 em Beauty e 0,44 em Electronics), sugerindo que leitores consideram avaliações negativas mais úteis para a tomada de decisão de compra.

**Vocabulário por domínio.** A análise de frequência de termos evidencia vocabulários claramente distintos: Beauty concentra-se em atributos como *hair*, *skin* e *product*, enquanto Electronics gira em torno de *sound*, *quality* e *headphones*. Palavras genéricas como *use*, *like* e *get* surgem em ambas as categorias, reforçando a necessidade de técnicas como TF-IDF para identificar os termos realmente discriminativos de cada domínio.
### 2.5 Instruções de Reprodução

Para reproduzir os resultados deste projeto:

1. Criar uma conta gratuita em [kaggle.com](https://www.kaggle.com)
2. Acesse `kaggle.com/settings > API > Create New Token` para obter o arquivo `kaggle.json`
3. Executar o notebook `Notebook.ipynb` no Google Colab — na célula de download, fazer upload do `kaggle.json` quando solicitado

---

## 3. Limpeza dos Dados

Antes de qualquer transformação linguística, o texto bruto passa por uma etapa de limpeza que remove ruído introduzido pela interface web da Amazon e normaliza o formato do texto. O resultado é armazenado na coluna `review_clean`, mantendo a coluna original `review_body` intacta para referência.

A limpeza é aplicada a cada review individualmente através de uma função sequencial com cinco etapas:

### 3.1 Remoção de HTML e URLs

O campo `review_body` provém diretamente da interface web da Amazon, onde os usuários escreviam as suas avaliações num editor de texto rico. Isso introduz dois tipos de ruído:

- **Tags HTML** — elementos como `<br />` (quebra de linha) que o browser renderizava visualmente mas que, em texto plano, aparecem como caracteres sem significado linguístico. A remoção é feita com regex `<[^>]+>`, que elimina qualquer sequência entre `<` e `>`.
- **Entidades HTML** — sequências como `&amp;` (`&`), `&lt;` (`<`) e `&#34;` (`"`) que representam caracteres especiais em HTML. São convertidas para o caractere real antes da remoção das tags, via `html.unescape()`.
- **URLs** — endereços web ocasionalmente incluídos nas reviews não carregam conteúdo semântico relevante para análise de sentimento ou classificação, e são removidos com o padrão `https?://\S+|www\.\S+`.

### 3.2 Expansão de Contrações

Antes da remoção de pontuação, as contrações verbais são expandidas para as suas formas completas usando a biblioteca `contractions`. Esta etapa é aplicada enquanto o apóstrofo ainda está presente no texto — expandir após remover a pontuação seria ineficaz porque a forma contraída já teria sido destruída.

| Contração | Forma expandida |
|---|---|
| `don't` | `do not` |
| `doesn't` | `does not` |
| `won't` | `will not` |
| `wouldn't` | `would not` |
| `can't` | `cannot` |
| `it's` | `it is` |

A expansão preserva os marcadores de negação (`not`) como tokens explícitos, o que é crítico para dois módulos posteriores: o **VADER** (cuja lógica de inversão de sentimento depende de reconhecer `not` no contexto) e os **classificadores supervisionados** (que passam a distinguir features como `not work` e `not recommend` das suas formas afirmativas).

**Limitação:** a biblioteca `contractions` expande apenas contrações verbais. Possessivos como `wife's` ou `product's` não são contrações — o apóstrofo é marcador de genitivo, não de elisão — e são corretamente preservados até à etapa de remoção de pontuação, onde o apóstrofo é então eliminado (`wife's` → `wife s`). Esta perda é aceitável porque o genitivo não altera a polaridade da frase.

### 3.3 Normalização para Minúsculas

Todo o texto é convertido para minúsculas após a expansão de contrações. A ordem é relevante: a biblioteca `contractions` funciona melhor em texto com capitalização original (`I'm`, `Don't`) do que em texto já em minúsculas.

### 3.4 Remoção de Pontuação e Caracteres Especiais

É aplicado um filtro que mantém apenas letras (`a–z`), dígitos (`0–9`) e espaços, substituindo qualquer outro caractere por um espaço. Como as contrações já foram expandidas na etapa 3.2, esta etapa elimina pontuação residual sem destruir negações.

A decisão de manter dígitos é deliberada: em Electronics, sequências como `4k`, `16gb` ou `usb 30` preservam informação técnica relevante para classificação de categoria e para a extração de entidades na Seção 6.

### 3.5 Remoção de Espaços e Quebras de Linha Extras

As etapas anteriores podem deixar múltiplos espaços consecutivos onde havia pontuação ou tags. Um último passo colapsa qualquer sequência de espaços em branco num único espaço e remove espaços nas extremidades.

### 3.6 Resultado

O exemplo abaixo usa uma review real com múltiplas contrações verbais, mostrando o efeito completo do pipeline:

**Antes:**
```
This boombox played one time, and then wouldn't work at all afterwards.
We tried multiple CDs and they spin, but don't play. Really disappointed
the 4 and 6 year old kids who it was a gift for. Find another boombox if
you want one that actually plays music.
```

**Depois:**
```
this boombox played one time and then would not work at all afterwards
we tried multiple cds and they spin but do not play really disappointed
the 4 and 6 year old kids who it was a gift for find another boombox if
you want one that actually plays music
```

As contrações `wouldn't` e `don't` foram expandidas para `would not` e `do not` — preservando os marcadores de negação como tokens explícitos. A pontuação residual (`,`, `.`) foi removida e o texto normalizado para minúsculas. O corpus resultante está em formato uniforme e pronto para tokenização.

---

## 4. Pré-processamento Textual

Com o texto limpo disponível na coluna `review_clean`, a Seção 3 do notebook aplica as transformações linguísticas que convertem o texto em unidades processáveis pelos modelos. O pipeline segue a ordem canônica: tokenização → remoção de stopwords → normalização morfológica (stemming ou lemmatização) → POS tagging.

### 4.1 Tokenização

A tokenização divide cada string de texto em uma lista de tokens usando `nltk.word_tokenize`, que implementa o Punkt tokenizer treinado para inglês. Como as contrações já foram expandidas na etapa de limpeza (`"don't"` → `"do not"` antes de chegar aqui), o tokenizer recebe texto sem apóstrofos e produz tokens limpos. A divisão por espaço seria insuficiente para casos como pontuação adjacente a palavras (`"great!"` → `["great", "!"]`), que o Punkt resolve corretamente.

O resultado é armazenado na coluna `tokens`. A distribuição de comprimento por categoria após tokenização, medida sobre as 200.000 reviews completas:

| Categoria | Média (tokens) | Desvio padrão | Mediana | P75 | Máximo | Mínimo |
|---|---:|---:|---:|---:|---:|---:|
| Beauty | 98,3 | 86,5 | 73 | 112 | 4.138 | 12 |
| Electronics | 128,9 | 148,8 | 86 | 145 | 7.443 | 5 |
| **Global** | **113,6** | — | **78** | — | **7.443** | **5** |

Electronics produz reviews com 18% mais tokens em mediana (86 vs 73), consistente com o padrão observado na EDA. O desvio padrão de Electronics (148,8) é quase o dobro do de Beauty (86,5), indicando maior variabilidade no comprimento — há uma cauda de reviews técnicas muito extensas que não tem equivalente em Beauty. A diferença entre média e mediana em ambas as categorias confirma a distribuição assimétrica à direita: a cauda de reviews longas (máx. 7.443 tokens) puxa a média para cima, tornando a mediana o indicador mais representativo do comprimento típico.

### 4.2 Remoção de Stopwords

A lista de stopwords combina duas fontes:

- **NLTK `stopwords.words("english")`** — 179 palavras funcionais da língua (artigos, preposições, pronomes, auxiliares)
- **Stopwords de domínio** — 12 palavras identificadas por análise de frequência: termos com ratio de ocorrência Beauty/Electronics entre 0,7 e 1,3 e frequência absoluta alta, sem poder discriminativo entre categorias

A lista final de stopwords de domínio é: `get`, `first`, `still`, `two`, `one`, `way`, `since`, `thing`, `though`, `see`, `every`, `many`.

A seleção aplicou dois critérios cumulativos medidos no corpus real: ratio Beauty/Electronics entre 0,7 e 1,3 (neutralidade entre categorias) **e** ratio 1★/5★ entre 0,7 e 1,3 (neutralidade de sentimento). Palavras que passavam no primeiro critério mas falhavam no segundo foram excluídas — `never`, `would`, `however`, `could` e `said` aparecem significativamente mais em reviews negativas; `always`, `need` e `also` aparecem mais em positivas.

Adicionalmente, `not`, `no` e `nor` foram **removidas da lista padrão do NLTK** (`STOP_WORDS -= {"not", "no", "nor"}`). Estas três palavras estão no NLTK por razões históricas ligadas à recuperação de informação, mas têm sinal de sentimento forte (ratio 1★/5★ de 1,68, 1,36 e 2,08 respectivamente). Com a expansão de contrações já implementada, `not` torna-se especialmente relevante — "do not work", "do not recommend" são features discriminativas.


### 4.3 Stemming — Porter Stemmer

O stemming aplica um conjunto de regras morfológicas para reduzir cada token à sua raiz. O algoritmo de Porter, implementado em `nltk.stem.PorterStemmer`, é o mais usado para inglês e opera em cinco fases de substituição de sufixos.

Exemplos de transformação:

| Original | Stem |
|---|---|
| running | run |
| studies | studi |
| happily | happili |
| batteries | batteri |
| broken | broken |

O stemming produz formas que podem não ser palavras válidas do dicionário (`studi`, `happili`). Isso é aceitável para tarefas onde o objetivo é reduzir o vocabulário e agrupar variações morfológicas, mas prejudica a interpretabilidade das features e a qualidade das word clouds.

O resultado é armazenado nas colunas `tokens_stemmed` (lista) e `text_stemmed` (string).

### 4.4 Lemmatização — WordNetLemmatizer com POS Tagging

A lemmatização reduz cada token à sua forma canônica de dicionário (o *lema*). Diferentemente do stemming, o resultado é sempre uma palavra válida. Para que o `WordNetLemmatizer` do NLTK resolva corretamente ambiguidades (ex: "leaves" pode ser substantivo ou verbo), cada token é primeiro classificado com `nltk.pos_tag` (Penn Treebank tagset) e o POS tag é convertido para o formato do WordNet antes de chamar o lematizador.

| Original | Stem (Porter) | Lemma (WordNet) |
|---|---|---|
| running | run | run |
| better | better | good |
| studies | studi | study |
| happily | happili | happily |
| batteries | batteri | battery |
| leaves | leav | leaf *(NOUN)* / leave *(VERB)* |
| broken | broken | break |

O ganho da lemmatização sobre o stemming é evidente nos casos onde o stemmer produz formas irreconhecíveis (`studi`, `batteri`, `leav`) — a lemmatização preserva palavras reais, o que é crítico para visualizações interpretáveis e para modelos que dependem de embeddings ou de léxicos externos.

O resultado é armazenado nas colunas `tokens_lemmatized` (lista) e `text_lemmatized` (string).

### 4.5 Impacto no Vocabulário

A normalização morfológica reduz o tamanho do vocabulário ao unificar variações da mesma raiz semântica. Os valores abaixo foram medidos sobre as 200.000 reviews completas:

| Representação | Vocabulário | Redução vs. bruto |
|---|---:|---:|
| Tokens brutos (sem stopwords) | 90.227 | — |
| Após stemming (Porter) | 63.563 | **29,6%** |
| Após lemmatização (WordNet) | 81.926 | **9,2%** |

O stemming reduz o vocabulário 3,2× mais que a lemmatização. Essa diferença reflete a estratégia de cada algoritmo: o Porter Stemmer colapsa formas que a lemmatização mantém separadas porque são lemas distintos — por exemplo, `"abbreviated"` e `"abbreviations"` são ambas reduzidas ao stem `"abbrevi"`, mas seus lemas são `"abbreviate"` e `"abbreviation"` (formas distintas com significado diferente).

A redução de vocabulário tem impacto direto na qualidade das representações vetoriais: um vocabulário menor produz matrizes TF-IDF menos esparsas, o que tende a beneficiar os classificadores. No entanto, como discutido na seção 4.6, a perda de interpretabilidade do stemming é um custo relevante neste projeto.

### 4.6 Decisão de Design: qual normalização usar nas seções seguintes

A coluna `text_lemmatized` é usada como input principal nas seções seguintes. A tabela mostra exemplos de transformações reais de palavras frequentes do corpus que produzem formas inválidas no stemmer:

| Palavra original | Stem (Porter) | Lema (WordNet) |
|---|---|---|
| really | realli | really |
| quality | qualiti | quality |
| little | littl | little |
| headphones | headphon | headphones |
| tried | tri | tried |
| cable | cabl | cable |
| easy | easi | easy |
| pretty | pretti | pretty |
| battery | batteri | battery |

O stemmer produz formas inexistentes — `realli`, `qualiti`, `littl`, `headphon`, `cabl`, `easi`, `pretti`, `batteri` — em palavras de alta frequência no corpus. A lemmatização preserva as formas originais em todos os casos.

Dois ganhos concretos da lemmatização medidos no corpus:

**Agrupamento semântico real.** `bought`, `buying` e `buys` convergem para `buy`, concentrando o sinal de intenção de compra numa única feature em vez de distribuído por três variantes.

**Redução de vocabulário suficiente.** A lemmatização reduz o vocabulário em 9,2% (de 90.227 para 81.926 tipos únicos). O stemming reduz 29,6% (para 63.563), mas a diferença não tem impacto prático — o TF-IDF com `max_features=30.000` já limita o vocabulário pelo threshold de frequência, tornando irrelevante a diferença de 18.000 tipos entre os dois métodos.

O stemming é mantido no notebook exclusivamente para demonstração comparativa.

---

## 5. Representação Vetorial e Busca Textual

### 5.1 Escolha das Técnicas

As características do corpus orientam diretamente a escolha das representações:

- **Texto de domínio especializado com vocabulário composto** — reviews de produtos usam expressões como *battery life*, *hair conditioner* e *sound quality* que perdem significado quando fragmentadas em unigrams. Bigramas são essenciais.
- **Dois domínios lexicalmente distintos** — o contraste entre Beauty e Electronics torna o TF-IDF especialmente eficaz: pondera alto os termos raros e discriminativos de cada domínio e baixo os termos genéricos compartilhados.

Foram aplicadas duas técnicas:

| Técnica | Configuração |
|---|---|
| **TF-IDF com bigramas** | 30k features, ngram\_range=(1,2), sublinear\_tf |
| **t-SNE** | LSA 100 dims como pré-processamento, perplexity=40 |

A busca por similaridade (cosseno) opera diretamente sobre os vetores TF-IDF.

### 5.2 TF-IDF com Bigramas

O vectorizer foi configurado com `max_features=30.000`, `min_df=5`, `max_df=0.95` e `sublinear_tf=True`. Os resultados reais sobre as 200.000 reviews completas:

| Métrica | Valor |
|---|---|
| Dimensões da matriz | 200.000 × 30.000 |
| Densidade | 0,1870% |
| Bigramas no vocabulário | 22.401 (74,7% das features) |

A baixa densidade é esperada em TF-IDF sobre linguagem natural — a maioria dos 30.000 termos não aparece numa dada review. A proporção elevada de bigramas (74,7%) reflete a riqueza de expressões compostas no domínio de reviews de produtos.

Os **15 termos de maior peso TF-IDF médio** por categoria, medidos sobre o corpus completo:

| Rank | Beauty | Electronics |
|:---:|---|---|
| 1 | not | not |
| 2 | product | sound |
| 3 | use | work |
| 4 | hair | use |
| 5 | like | good |
| 6 | skin | would |
| 7 | would | headphone |
| 8 | smell | buy |
| 9 | make | great |
| 10 | work | quality |
| 11 | look | cable |
| 12 | well | well |
| 13 | good | speaker |
| 14 | really | ear |
| 15 | buy | like |

**Destaque: `not` lidera em ambas as categorias** com o maior peso TF-IDF médio — resultado direto da decisão de preservar as negações como tokens explícitos na etapa de limpeza (expansão de contrações + remoção de `not` da lista de stopwords). O sinal de negação está presente e ativo nas representações vetoriais.

A separação de domínio é evidente nos termos seguintes: *hair*, *skin* e *smell* são exclusivos de Beauty; *sound*, *headphone*, *cable*, *speaker* e *ear* são exclusivos de Electronics. Os termos compartilhados (*use*, *work*, *good*, *well*, *buy*) têm pesos similares nas duas categorias — exatamente o comportamento esperado do TF-IDF, que penaliza termos ubíquos.

Os **20 bigramas de maior peso TF-IDF médio** por categoria revelam padrões de linguagem ainda mais específicos:

| Rank | Beauty | Electronics |
|:---:|---|---|
| 1 | use product | sound quality |
| 2 | would not | not work |
| 3 | work well | would not |
| 4 | product not | work great |
| 5 | not use | work well |
| 6 | not work | could not |
| 7 | not like | work fine |
| 8 | not buy | not buy |
| 9 | smell like | stop work |
| 10 | look like | sound good |
| 11 | not sure | sound great |
| 12 | not know | not even |
| 13 | hair not | ear bud |
| 14 | could not | good sound |
| 15 | not even | not use |
| 16 | feel like | great sound |
| 17 | waste money | not know |
| 18 | not recommend | not recommend |
| 19 | not really | hdmi cable |
| 20 | sensitive skin | listen music |

Os bigramas de negação (`would not`, `not work`, `not buy`, `could not`, `not recommend`) dominam o top-20 de ambas as categorias, confirmando que a preservação de `not` como token é fundamental para capturar o discurso de insatisfação. Em Beauty surgem bigramas sensoriais (`smell like`, `feel like`, `look like`) e de domínio (`sensitive skin`, `hair not`); em Electronics predominam bigramas de avaliação de desempenho (`sound quality`, `work great`, `work fine`) e de especificação (`ear bud`, `hdmi cable`, `listen music`).

### 5.3 Busca por Similaridade

A query passa pelo mesmo pipeline de pré-processamento do corpus (limpeza → tokenização → remoção de stopwords → lemmatização com POS tagging) e é transformada pelo TF-IDF treinado. A **similaridade por cosseno** é calculada entre o vetor da query e todos os vetores do corpus.

**Resultados reais das 3 consultas (resultado mais relevante de cada):**

**Consulta 1 — *"battery life dies quickly"***

| Score | Categoria | Rating |
|---|---|:---:|
| 0,3886 | Electronics | 2★ |

> *"The battery box is heavy and annoying. The batteries die very quickly for the bass boost. The sound is clean but the…"*

Resultado de Electronics com menção direta a "batteries die very quickly" — a query foi mapeada precisamente para o contexto de problema de bateria. Os scores desta consulta (0,32–0,39) são moderados porque *battery* é discriminativo de Electronics.

**Consulta 2 — *"moisturizing conditioner dry damaged frizzy hair"***

| Score | Categoria | Rating |
|---|---|:---:|
| 0,3677 | Beauty | 3★ |

> *"I didn't really notice a big difference in my hair. I have a very frizzy hair so I was expecting more. The brush is…"*

Resultado de Beauty com vocabulário de domínio altamente específico — todos os 5 resultados retornados foram de Beauty, sem nenhum de Electronics. O rating de 3★ ilustra o padrão já observado na análise de sentimento: a query descreve um problema (cabelo frisado e danificado) que aparece tanto em reviews positivas (produto resolveu) como negativas (produto não ajudou). O sistema recupera corretamente por tópico, não por sentimento.

**Consulta 3 — *"stopped working waste of money"***

| Score | Categoria | Rating |
|---|---|:---:|
| 0,4344 | Electronics | 1★ |

> *"This Product sounds really great and at the beginning played fairly well. I was really impressed with its quality. But…"*

Os scores desta consulta são os mais altos das três (0,38–0,43) porque o vocabulário de reclamação genérica (*stopped working*, *waste of money*) é muito frequente em reviews negativas de ambas as categorias. O resultado misto entre Electronics e Beauty nos top-5 é o comportamento esperado: a query não contém termos específicos de domínio.

### 5.4 Visualização com t-SNE

O t-SNE reduz os vetores TF-IDF de 30.000 dimensões para 2D. Como o t-SNE é inviável diretamente em 30.000 dimensões, aplica-se primeiro **TruncatedSVD com 100 componentes** como pré-processamento. Aplicado sobre uma amostra estratificada de **5.000 reviews** (500 por estrela por categoria).

**Por categoria:** a separação entre Beauty e Electronics é claramente visível. Beauty concentra-se na região superior-esquerda e Electronics na região inferior-direita, com uma zona de sobreposição no centro onde o vocabulário genérico compartilhado (*work*, *good*, *buy*) faz os dois domínios convergirem. Surgem também subclusters isolados — um pequeno cluster no topo e outro na base-direita — que provavelmente correspondem a reviews com vocabulário muito específico de nicho.

**Por sentimento:** ao contrário da separação por categoria, o espaço 2D não apresenta gradiente de sentimento visível. Reviews de 1★ e 5★ estão distribuídas de forma entremesclada por toda a nuvem, sem separação espacial clara. Este resultado confirma diretamente o que os classificadores encontraram na Seção 6: o espaço TF-IDF separa domínios com facilidade mas não separa sentimento de forma linear — a linguagem de reviews positivas e negativas partilha muito vocabulário, e as diferenças estão em padrões composicionais (negação, contraste) que a projeção 2D não consegue capturar.

---

## 6. Análise de Sentimento e Classificação

### 6.1 VADER: Análise Lexical de Sentimento

O VADER foi aplicado sobre a coluna `review_clean` (contrações expandidas, marcadores de negação preservados) para obter um **compound score** entre −1 e +1 para todas as 200.000 reviews.

#### Score médio por star_rating

| Star Rating | Compound médio |
|:---:|---:|
| 1★ | −0,028 |
| 2★ | 0,193 |
| 3★ | 0,427 |
| 4★ | 0,671 |
| 5★ | 0,754 |

A progressão é monotônica, confirmando que o VADER captura a tendência geral do sentimento. No entanto, os valores absolutos revelam dois problemas importantes.

**Problema 1 — Reviews 1★ quase neutras para o VADER.** O score médio de −0,028 nas reviews de 1 estrela é próximo de zero, indicando que o VADER não reconhece a insatisfação expressa nessas reviews. Isso ocorre porque reviewers negativos frequentemente descrevem qualidades do produto antes de expor o problema ("*great sound quality, but stopped working after a week*") — o léxico positivo da introdução compensa o léxico negativo da reclamação.

**Problema 2 — Reviews 2★ com score positivo.** Um compound médio de 0,193 em reviews de 2 estrelas, que pela escala da Amazon representam insatisfação, reforça o padrão acima. A linguagem de reviews moderadamente negativas é frequentemente ambígua.

#### Concordância VADER vs star_rating

Usando os limiares padrão do VADER (compound ≥ 0,05 → positivo; ≤ −0,05 → negativo; caso contrário → neutro) e agrupando os ratings em três polaridades esperadas (1–2★ = negativo, 3★ = neutro, 4–5★ = positivo):

| Star Rating | Concordância com VADER |
|:---:|---:|
| 1★ | 50,5% |
| 2★ | 36,5% |
| 3★ | **3,2%** |
| 4★ | 89,2% |
| 5★ | 93,1% |
| **Global** | **54,5%** |

A concordância global de **54,5%** demonstra que o VADER, aplicado diretamente às reviews sem adaptação, não substitui o rótulo `star_rating` como indicador de sentimento — apenas se correlaciona com ele.

O resultado mais relevante é o da **classe 3★, com apenas 3,2% de concordância**. A distribuição das polaridades VADER nas reviews de 3 estrelas mostra:

| Polaridade VADER | % das reviews 3★ |
|---|---:|
| Positivo | 74,9% |
| Negativo | 21,9% |
| Neutro | **3,2%** |

O heatmap de concordância confirma este padrão em todas as classes: das reviews negativas (1–2★), 52,4% são classificadas como positivas pelo VADER; das reviews neutras (3★), 74,9% são classificadas como positivas; apenas as reviews positivas (4–5★) têm concordância alta com o VADER (91,2%). O VADER acerta bem quando o sentimento é forte e positivo, mas falha sistematicamente em distinguir insatisfação de ambivalência.

Ou seja, o VADER classifica **74,9% das reviews de opinião mista como positivas**. Este achado tem uma explicação linguística direta: reviews de 3 estrelas costumam reconhecer qualidades do produto ("*good build quality*", "*nice design*") antes de apontar as limitações, e o VADER, sendo um método léxico sem contexto global, é dominado pelo vocabulário de elogio da primeira parte da review.

As classes extremas (4★ e 5★) apresentam concordância alta (89,2% e 93,1%), confirmando que o VADER é eficaz para identificar sentimento fortemente positivo, mas inadequado como método único de classificação quando o objetivo é distinguir as classes intermediárias.

---

### 6.2 Classificação Supervisionada

Os ratings foram agrupados em três classes para treinamento dos classificadores:

| Classe | Ratings incluídos | Justificativa |
|---|---|---|
| `negative` | 1★, 2★ | Insatisfação explícita |
| `neutral` | 3★ | Opinião mista, ambivalente |
| `positive` | 4★, 5★ | Satisfação expressa |

**Features:** vetores TF-IDF com bigramas (30.000 features, `sublinear_tf=True`), calculados sobre os tokens lemmatizados.  
**Divisão:** 80% treino (160.000 reviews) / 20% teste (40.000 reviews), estratificada por classe.  
**Distribuição no teste:** 16.000 negative · 8.000 neutral · 16.000 positive.

**Nota sobre o balanceamento:** a amostra original foi estratificada com 20.000 reviews por estrela, produzindo classes balanceadas (40% negative, 20% neutral, 40% positive) em vez da distribuição real do dataset (~75% positive). Esta é uma escolha deliberada: com distribuição natural, um modelo que previsse sempre "positive" atingiria 75% de accuracy sem aprender nada útil. O balanceamento força o modelo a aprender features discriminativas para cada classe e torna as métricas por classe comparáveis entre si.

#### Naive Bayes (alpha=0,1)

| Classe | Precision | Recall | F1-score | Support |
|---|:---:|:---:|:---:|---:|
| negative | 0,709 | 0,815 | 0,759 | 16.000 |
| neutral | 0,510 | 0,143 | 0,224 | 8.000 |
| positive | 0,707 | 0,855 | 0,774 | 16.000 |
| **macro avg** | **0,642** | **0,605** | **0,585** | 40.000 |
| **weighted avg** | **0,668** | **0,697** | **0,658** | 40.000 |
| **accuracy** | | | **0,697** | 40.000 |

#### Regressão Logística (C=1,0)

| Classe | Precision | Recall | F1-score | Support |
|---|:---:|:---:|:---:|---:|
| negative | 0,750 | 0,831 | 0,788 | 16.000 |
| neutral | 0,490 | 0,289 | 0,364 | 8.000 |
| positive | 0,775 | 0,851 | 0,811 | 16.000 |
| **macro avg** | **0,672** | **0,657** | **0,654** | 40.000 |
| **weighted avg** | **0,708** | **0,730** | **0,713** | 40.000 |
| **accuracy** | | | **0,730** | 40.000 |

#### Comparação dos modelos

| Modelo | Accuracy | F1 macro | F1 weighted | Prec. macro | Recall macro |
|---|:---:|:---:|:---:|:---:|:---:|
| Naive Bayes | 0,697 | 0,585 | 0,658 | 0,642 | 0,605 |
| Regressão Logística | **0,730** | **0,654** | **0,713** | **0,672** | **0,657** |

A **Regressão Logística supera o Naive Bayes** em todas as métricas. A diferença é mais expressiva na classe `neutral`: F1 de 0,364 vs 0,224 — ganho de 62% no F1 da classe mais difícil.

#### Análise dos resultados

**O gargalo é a classe `neutral` em ambos os modelos.** O F1 de 0,364 (LR) e 0,224 (NB) na classe `neutral` contrasta fortemente com os valores de 0,76–0,81 nas classes `negative` e `positive`. As matrizes de confusão mostram que o Naive Bayes classificou erroneamente 3.417 das 8.000 reviews neutras como positivas e 3.437 como negativas, deixando apenas 1.146 corretas (14,3% de recall). A Regressão Logística melhora para 2.311 corretas (28,9% de recall), mas o erro principal mantém-se: 2.532 reviews neutras classificadas como positivas e 3.157 como negativas — o modelo ainda não consegue capturar a ambivalência linguística das reviews de 3★.

**O Naive Bayes falha mais no recall da classe `neutral` (0,143)**, classificando as reviews de 3★ quase igualmente entre negativo (3.437) e positivo (3.417). Isso reflete a premissa de independência condicional do modelo, que não consegue capturar a estrutura composicional de frases como "*boa qualidade, mas não recomendo*".

**A Regressão Logística é mais calibrada:** melhora o recall de `neutral` para 0,289 e reduz erros nas classes extremas — apenas 1.273 reviews positivas classificadas como negativas (vs. 1.906 no NB) e 1.417 reviews negativas classificadas como positivas (vs. 2.263 no NB). A penalização L2 e a capacidade de aprender pesos negativos para features permitem capturar padrões de negação e contraste que o Naive Bayes ignora.

**Coerência entre VADER e classificadores.** O F1 macro de 0,654 da Regressão Logística, combinado com a concordância de apenas 54,5% do VADER, confirma que a ambiguidade das reviews de 3★ é um problema linguístico real do corpus — e não uma limitação dos modelos individualmente.

---

## 7. NER, Extração de Informação e Grafo de Conhecimento

### 7.1 NER com spaCy

O modelo `en_core_web_sm` foi aplicado sobre uma amostra estratificada de **10.000 reviews** (1.000 por estrela por categoria) em passagem única, com os componentes `tagger`, `parser` e `lemmatizer` desativados para eficiência. Foram monitorados cinco tipos de entidade: **ORG**, **PRODUCT**, **MONEY**, **CARDINAL** e **DATE**.

#### Volume e distribuição de entidades extraídas

| Tipo | Entidades extraídas |
|---|---:|
| ORG | 9.680 |
| CARDINAL | 6.361 |
| DATE | 6.189 |
| MONEY | 1.813 |
| PRODUCT | 587 |
| **Total** | **24.630** |

O tipo **ORG** é o mais frequente — esperado, pois revisores citam fabricantes e varejistas para contextualizar comparações de preço e qualidade. **CARDINAL** supera **DATE** em volume, refletindo que reviews usam quantidades numéricas intensamente (estrelas, meses, valores). O tipo **PRODUCT** é o menos frequente: o modelo `sm` foi treinado predominantemente em texto jornalístico e tem menor cobertura de nomes de produto informais usados em reviews.

#### Marcas mais mencionadas por categoria

| Rank | Beauty | Electronics |
|:---:|---|---|
| 1 | amazon | amazon |
| 2 | gillette | sony |
| 3 | panasonic | ipod |
| 4 | braun | usb |
| 5 | asin | apple |
| 6 | conair | rca |
| 7 | lot | ipad |
| 8 | revlon | asin |
| 9 | mac | sennheiser |
| 10 | never | iphone |
| 11 | clarisonic | samsung |
| 12 | l'oreal | logitech |

**Amazon lidera em ambas as categorias** com margem expressiva — os revisores citam o varejista ao comparar preços, mencionar o processo de compra ou referenciar vendedores terceiros. Em Beauty, as marcas refletem o segmento de grooming e cuidados (Gillette, Braun para barbeadores; Conair, Revlon, Clarisonic para cuidados capilares e de pele). Em Electronics, a lista é dominada pelo ecossistema Apple (iPod, iPad, iPhone), Sony e fabricantes de áudio (Sennheiser, RCA).

---

### 7.2 Extração com Regex

Seis padrões foram aplicados sobre o campo `review_body` em minúsculas para capturar informação estrutural não reconhecida pelo NER:

| Padrão | Ocorrências | Exemplos mais frequentes |
|---|---:|---|
| Duração | 1.480 | `2 weeks`, `2 months`, `6 months`, `2 years`, `3 months` |
| Preço ($) | 1.316 | `$10`, `$20`, `$100`, `$50`, `$30` |
| Memória/Storage | 221 | `8gb`, `4gb`, `32gb`, `16gb`, `2gb` |
| Resolução | 69 | `1080p`, `720p`, `4k` |
| USB | 12 | `usb 2.0`, `usb 3.0`, `usb3` |
| SPF | 8 | `spf 15`, `spf 30`, `spf 50` |

**Duração** é o padrão mais frequente (1.480 ocorrências), revelando que os revisores descrevem extensamente o tempo de uso antes de opinar — "*stopped working after 2 weeks*", "*worked great for 6 months*". Este padrão é um proxy indireto da durabilidade percebida do produto e o argumento mais recorrente tanto em reviews positivas como negativas.

**Preço** aparece em 1.316 contextos, confirmando que comparação de custo-benefício é central no discurso de reviews. As faixas dominantes ($10–$100) coincidem com o ticket médio de ambas as categorias.

**SPF** é quase exclusivo de Beauty (produtos de proteção solar e bases com FPS), validando que os padrões de regex capturam vocabulário de domínio específico que o NER genérico do spaCy ignora.

---

### 7.3 Normalização com Distância de Levenshtein

A distância de Levenshtein foi aplicada às entidades ORG com frequência ≥ 3 para fundir variantes ortográficas antes da construção do grafo. Duas entidades são fundidas se a distância de edição for ≤ 2 e a diferença de comprimento for ≤ 2.

**200 variantes foram normalizadas.** Exemplos de fusões corretas:

| Variante | Forma canônica | Justificativa |
|---|---|---|
| `Ipod`, `IPOD` | `iPod` | Variações de capitalização |
| `sony`, `SONY` | `Sony` | Minúsculas/maiúsculas vs. original |

**Limitação identificada com maior impacto:** o corpus ampliado (10.000 reviews) expõe mais claramente os falsos positivos do critério de distância ≤ 2 para siglas curtas:

| Variante fundida | Canônico (incorreto) | Problema |
|---|---|---|
| `iPad` (68x) | `iPod` (334x) | Produtos distintos da Apple |
| `LCD` (46x) | `RCA` (84x) | Tecnologias distintas |
| `HP` (29x) | `IR` (43x) | Marcas sem relação |
| `JVC` (28x) | `DAC` (29x) | Marca fundida com acrônimo técnico |
| `MAC` (26x) | `DAC` (29x) | Acrônimo ambíguo: MAC Cosmetics (Beauty), Mac (Apple) ou endereço de rede — fundido com conversor de áudio |
| `UPS` (25x) | `USB` (206x) | Acrônimo ambíguo: UPS (transportadora), UPS (no-break/fonte ininterrupta) — fundido com protocolo de conectividade |

Estas fusões são semanticamente incorretas. A mitigação seria impor comprimento mínimo de 5 caracteres antes de aplicar Levenshtein, excluindo siglas de 3–4 letras que são particularmente propensas a colisões por distância de edição baixa.

---

### 7.4 Grafo de Co-ocorrência de Entidades

#### Construção

O grafo foi construído a partir dos pares de entidades ORG e PRODUCT que co-ocorrem na mesma review, após normalização Levenshtein:

- **Nós:** entidades com frequência ≥ 3 no vocabulário ORG+PRODUCT (80 candidatas)
- **Arestas:** co-ocorrência na mesma review; peso = número de reviews com ambas as entidades
- **Filtragem:** arestas com peso < 2 removidas; nós isolados descartados

**Grafo resultante: 65 nós e 210 arestas** 

#### Centralidade de grau

| Entidade | Grau centralidade | Domínio |
|---|:---:|---|
| amazon | 0,672 | Ambas |
| ipod | 0,484 | Electronics |
| sony | 0,453 | Electronics |
| usb | 0,438 | Ambas |
| rca | 0,359 | Ambas |
| dac | 0,359 | Ambas |
| asin | 0,234 | Ambas |
| apple | 0,234 | Electronics |
| lot | 0,219 | Ambas |
| iphone | 0,203 | Electronics |

#### Betweenness centrality

| Entidade | Betweenness | Domínio |
|---|:---:|---|
| amazon | 0,346 | Ambas |
| ipod | 0,208 | Electronics |
| sony | 0,178 | Electronics |
| rca | 0,096 | Ambas |
| usb | 0,088 | Ambas |
| radio shack | 0,073 | Electronics |
| buy | 0,070 | Ambas |
| xbox | 0,050 | Electronics |

#### Comunidades detectadas

O algoritmo greedy modularity identificou **5 comunidades**:

| Comunidade | Nós | Interpretação |
|:---:|---|---|
| 1 | amazon, buy, panasonic, roku, amazon.com, pioneer (23 nós) | Contexto de compra e marcas generalistas |
| 2 | ipod, usb, rca, apple, iphone, samsung (21 nós) | Ecossistema Apple + periféricos |
| 3 | sony, dac, asin, lot, ir, sennheiser (15 nós) | Ecossistema Sony/áudio de alta fidelidade |
| 4 | apple tv, logitech, hdcp, mondo (4 nós) | Dispositivos de streaming e conectividade |

#### Pergunta analítica: quais entidades são pontes entre domínios?

**Amazon** mantém-se a entidade mais central (grau 0,672; betweenness 0,346), confirmando o padrão já descrito: é uma entidade de contexto de compra, não de produto, e por isso conecta os dois domínios.

**iPod** (betweenness 0,208) supera USB como segunda maior ponte, refletindo que o iPod é referenciado em comparações com uma variedade ampla de acessórios e produtos compatíveis. **Sony** (betweenness 0,178) actua como hub do cluster de áudio de alta fidelidade.

**Radio Shack** (betweenness 0,073) aparece como ponte surpreendente — é um varejista de electrónica que os revisores citam ao comparar onde comprar ou encontrar peças, funcionando como segundo nó de contexto de compra no grafo.

As entidades de **Beauty** (braun, fuze) têm grau muito baixo e ficam na periferia do grafo — os revisores de Beauty co-mencionam marcas com muito menos frequência do que os revisores de Electronics, onde comparações de compatibilidade técnica entre produtos são estruturalmente mais comuns.

---

## 8. Síntese Final

### 8.1 O que o pipeline revelou sobre o corpus

Este projeto aplicou um pipeline completo de PLN sobre 200.000 avaliações de produtos Amazon nas categorias Beauty e Electronics. Os resultados de cada seção convergiram para um conjunto coerente de achados sobre a linguagem de reviews de consumidores.

**As reviews de 3 estrelas são o problema central do corpus.** Este padrão emergiu de forma independente em três seções distintas: o VADER classificou 74,9% das reviews de 3★ como positivas; o Naive Bayes obteve F1 de 0,224 nessa classe; a Regressão Logística chegou a 0,364. O fenômeno tem uma explicação linguística consistente — revisores que atribuem avaliação média tendem a usar vocabulário positivo para descrever qualidades do produto antes de expor as limitações, e tanto métodos lexicais quanto modelos supervisionados são dominados pela primeira parte da review. Este não é um problema dos modelos; é uma propriedade da linguagem de avaliação ambivalente.

**Os dois domínios têm perfis linguísticos distintos e complementares.** A análise TF-IDF confirmou que *hair*, *skin* e *smell* são discriminativos de Beauty, enquanto *sound*, *headphone*, *cable* e *speaker* identificam Electronics. O NER reforçou esta separação: Beauty cita marcas de grooming e cuidados pessoais (Gillette, Braun, Conair); Electronics é dominada por fabricantes de áudio e ecossistemas digitais (Sony, Apple, Logitech). O grafo de co-ocorrência formalizou este contraste em 5 comunidades estruturalmente separadas.

**A durabilidade é a dimensão mais citada nas reviews.** O padrão de regex "duração" foi o mais frequente (1.480 ocorrências em 10.000 reviews), superando preços (1.316) e especificações técnicas. Expressões como *"stopped working after 2 weeks"* e *"still working after 6 months"* aparecem consistentemente e funcionam como o argumento central de recomendação ou rejeição — mais do que características estéticas ou funcionais do produto.

**Amazon domina o grafo como entidade de contexto, não de produto.** Com grau de centralidade 0,672 e betweenness 0,346, Amazon é a entidade mais conectada do corpus. Este resultado revela que os revisores escrevem sobre a experiência de compra (preço, devolução, entrega) tanto quanto sobre o produto em si — o que implica que qualquer análise de entidades neste corpus precisa distinguir entidades de produto de entidades de contexto transacional.

---

### 8.2 Desempenho comparativo das técnicas

| Técnica | Aplicação | Resultado-chave |
|---|---|---|
| TF-IDF + bigramas | Representação vetorial | 30.000 features; 74,7% bigramas; separação lexical clara entre domínios |
| Busca por cosseno | Recuperação de informação | Consultas específicas de domínio retornam 100% do domínio correto; consultas genéricas retornam resultados mistos |
| t-SNE sobre LSA | Visualização | Separação visual clara por categoria; sobreposição nas classes 2–4★ antecipou dificuldade dos classificadores |
| VADER | Sentimento lexical | Concordância global 54,5%; eficaz para extremos (4★: 89,2%; 5★: 93,1%); falha em reviews ambivalentes (3★: 3,2%) |
| Naive Bayes | Classificação supervisionada | Accuracy 0,697; F1 macro 0,585; rápido mas fraco na classe neutral |
| Regressão Logística | Classificação supervisionada | Accuracy 0,730; F1 macro 0,654; melhor em todas as métricas |
| NER spaCy | Extração de entidades | 24.630 entidades em 10.000 reviews; ORG domina; PRODUCT subrepresentado pelo modelo `sm` |
| Regex | Extração estrutural | Duração (1.480) e preço (1.316) lideram; captura padrões que o NER ignora: SPF, especificações técnicas |
| Levenshtein | Normalização | 200 variantes fundidas; eficaz para capitalização e typos; falsos positivos graves em siglas curtas |
| Grafo NetworkX | Conhecimento estruturado | 65 nós, 210 arestas, 5 comunidades; revela ecossistemas de produto e entidades de contexto |

---

### 8.3 Limitações e possíveis extensões

**Limitação principal: a classe neutral.** O F1 de 0,364 na classe `neutral` (reviews de 3★) é o teto de desempenho mais crítico do pipeline. Uma extensão natural seria treinar um classificador binário (negativo vs. positivo) excluindo os 3★, ou explorar modelos que capturam contexto sequencial — LSTM ou fine-tuning de BERT sobre o corpus — onde a estrutura composicional das frases ambivalentes pode ser aprendida.

**Levenshtein para siglas curtas.** Com 200 variantes normalizadas, o critério de distância ≤ 2 produziu falsos positivos graves — `iPad`→`iPod`, `MAC`→`DAC`, `UPS`→`USB` — porque siglas de 3–4 letras colidem facilmente por edição. A solução é impor comprimento mínimo de 5 caracteres antes de aplicar Levenshtein.

**Grafo dominado por Electronics.** Das 5 comunidades detectadas, 3 são exclusivamente de Electronics (ecossistema Apple, Sony/áudio, contexto de compra) e as entidades de Beauty ficam na periferia. Uma extensão seria construir grafos separados por categoria para revelar as relações internas do domínio Beauty, onde as co-ocorrências de marcas são menos frequentes mas potencialmente mais informativas sobre preferências de ingredientes e formulações.

**Cobertura temporal.** O corpus cobre 1999–2015, com 65% das reviews concentradas em 2012–2015. Produtos e marcas mencionados refletem este período — não há cobertura de categorias como *smart home*, *wearables* ou serviços de streaming que dominaram a segunda metade da década de 2010. Os resultados devem ser interpretados dentro deste contexto temporal.

---

### 8.4 Conclusão para stakeholder não técnico

**O que este projeto entrega na prática:** um sistema capaz de ler uma avaliação de produto e determinar automaticamente se é positiva, negativa ou mista, com acurácia de 73,0%. Para um catálogo com milhares de produtos novos por semana, isto permite triagem automática de feedback sem leitura manual.

**O que o texto revela além da estrela:** os revisores comunicam mais sobre *durabilidade* do que sobre qualquer outra dimensão — "parou de funcionar depois de 2 semanas" é o argumento mais recorrente em avaliações negativas de ambas as categorias. Empresas que monitoram este padrão conseguem identificar problemas de qualidade antes que se reflitam nas médias de rating.

**A fronteira de Electronics e Beauty no discurso do consumidor:** os dois domínios têm vocabulários tão distintos que um modelo treinado no texto consegue distingui-los com alta confiança. A única sobreposição relevante ocorre no contexto de compra — Amazon, preço, devolução — que é transversal a qualquer categoria e não reflete a experiência com o produto em si.
