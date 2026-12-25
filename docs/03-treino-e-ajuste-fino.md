# Treino e ajuste fino, passo a passo

Tudo está no notebook [notebooks/treino_kaggle.ipynb](../notebooks/treino_kaggle.ipynb), rodado no Kaggle
(GPU gratuita), com `ultralytics==8.4.254`.

## 1. Montar o dataset

`build_dataset.py` junta três fontes, cada uma cobrindo uma falha das outras:

| Fonte | Quantidade | Cobre |
|---|---:|---|
| Sintéticas | 3.000 | fusível em qualquer posição; caixas que nunca fotografamos |
| Fotos reais | 16 | luz, plástico, sombra e câmera de verdade |
| Trocas digitais | 30 por foto | configurações diferentes da única que existe nas fotos |

**Divisão por foto:** 11 para treino, 2 para validação (escolhem a melhor época) e 3 para teste (só a nota final).
As trocas seguem a foto de origem. Sem isso, variações quase iguais cairiam no treino e no teste, e a nota
sairia alta e falsa.

## 2. Olhar os rótulos antes de treinar

O notebook mostra uma imagem de cada fonte com as caixas desenhadas. Rótulo errado é a causa mais comum de
modelo ruim, e é muito mais barato ver isso antes de gastar GPU.

## 3. Etapa 1: transferência de aprendizado

Não começamos do zero. O `yolo26s.pt` já viu as fotos do COCO e sabe achar bordas, formas e cores; aqui ele
aprende as nossas 8 classes, com sintéticas, reais e trocas juntas.

| Parâmetro | Valor | Por quê |
|---|---|---|
| `imgsz` | 1280 | o fusível é pequeno na foto; o padrão (640) perde o número |
| `epochs` / `patience` | 100 / 20 | para sozinho se a validação não melhorar por 20 épocas (na primeira rodada, parou na 66) |
| `batch` | 8 | cabe na memória da T4 |
| `mosaic` / `close_mosaic` | 1.0 / 10 | monta 4 imagens numa só para variar a escala; desliga nas 10 últimas épocas |
| `scale`, `translate`, `degrees` | 0,5 / 0,1 / 5 | distância, enquadramento e inclinação da foto |
| `hsv_h` | 0,005 | **quase zero: a cor identifica o fusível**; mudar o matiz trocaria a classe |
| `hsv_s`, `hsv_v` | 0,4 / 0,4 | variação de saturação e de luz |
| `fliplr`, `flipud` | 0 / 0 | número espelhado não existe |

### Como acompanhar

- `box_loss` (erro da posição) e `cls_loss` (erro da classe) devem **cair**.
- `mAP50` deve **subir**.
- Se o treino melhora e a validação piora, o modelo está decorando (*overfitting*).

| Métrica | O que responde |
|---|---|
| Precisão | das caixas marcadas, quantas estavam certas |
| Recall | dos fusíveis que existiam, quantos foram achados |
| mAP50 | resumo dos dois, aceitando 50% de sobreposição da caixa |
| mAP50-95 | o mesmo, exigindo caixas cada vez mais justas |
| Matriz de confusão | **quem é confundido com quem**, ou seja, o que melhorar |

## 4. Etapa 2: ajuste fino

Parte do melhor modelo da etapa 1 e treina **só com fotos reais e trocas**, com passos pequenos.

| Parâmetro | Valor | Por quê |
|---|---|---|
| `optimizer` / `lr0` | AdamW / 0,0005 | passos pequenos, para não apagar o que já foi aprendido. Com o otimizador `auto`, o `lr0` é ignorado |
| `warmup_epochs` | 1 | começa devagar |
| `freeze` | 10 | congela as primeiras camadas, que já sabem ver formas e cores |
| `mosaic` | 0 | imagens como as que o operador vai enviar |
| `scale` | 0,3 | menos variação de tamanho que na etapa 1 |
| `epochs` / `patience` | 30 / 10 | ajuste curto |

## 5. A nota que importa: o laudo

mAP mede caixas. O operador quer saber se **o erro foi apontado**, então o notebook monta o laudo das 93 imagens
de teste (3 fotos reais e 90 trocas) e compara com o gabarito.

Na primeira rodada de treino, com a versão do código do laudo daquele momento:

| | Etapa 1 | Etapa 2 (ajuste fino) |
|---|---:|---:|
| Caixas com erro que saíram APROVADAS | 0 | 0 |
| Fotos sem laudo | 0 | 0 |
| Posições erradas apontadas (de 1.838) | 1.833 | 1.837 |
| **Alarmes falsos** (de 4.577 posições certas) | **56** | **1** |

É aqui que se vê o efeito do ajuste fino: os alarmes falsos caíram de 56 para 1.

O arquivo do modelo dessa rodada se perdeu (ver abaixo). O modelo atual veio de uma nova rodada do mesmo
notebook, e os números dele, medidos no PC, estão no [README](../README.md#resultados). Na validação dele
(2 fotos reais e suas trocas): precisão 1,0, recall 1,0, mAP50 1,0 e mAP50-95 0,97. Valores tão altos são
esperados quando validação e treino mostram a mesma caixa.

## 6. Duas armadilhas do Kaggle

- **Draft Session apaga os arquivos** quando a sessão encerra. Para o treino longo, use
  **Save Version → Save & Run All**: o `best.pt` fica na aba *Output* da versão.
- Pelo navegador, o `best.pt` pode baixar como `best.zip`. O zip **é** o modelo: renomeie para `best.pt`, sem
  extrair.

## 7. Se precisar melhorar

Mude **uma coisa por vez** e compare a tabela do laudo: mais fotos reais de caixas diferentes (o que mais deve
ajudar), mais sintéticas, mais variação de luz (`hsv_v`) ou outro modelo base (`yolo11s.pt`).
