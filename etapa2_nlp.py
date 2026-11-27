import html
import json
import os
import re
from collections import defaultdict

import numpy as np
import requests
import spacy
import torch
from spacy.language import Language
from spacy.tokens import Token
from transformers import AutoModel, AutoTokenizer, pipeline

# 1. REGISTRO DE EXTENSÕES NOS TOKENS DO SPACY
if not Token.has_extension("sentimento_contexto"):
    Token.set_extension("sentimento_contexto", default="NEUTRO")
if not Token.has_extension("score_contexto"):
    Token.set_extension("score_contexto", default=0.0)

MODELO_TRANSFORMER = "distilbert-base-uncased-finetuned-sst-2-english"

print("[*] A carregar modelo Transformer (DistilBERT) para sentimentos e embeddings contextuais...")
classificador_sentimento = pipeline(
    "sentiment-analysis",
    model=MODELO_TRANSFORMER,
    truncation=True,
    max_length=512,
)
tokenizer_bert = AutoTokenizer.from_pretrained(MODELO_TRANSFORMER)
modelo_bert = AutoModel.from_pretrained(MODELO_TRANSFORMER)
modelo_bert.eval()


def classificar_polaridade_frase(texto):
    if not texto:
        return "NEUTRO", 0.0
    resultado = classificador_sentimento(texto)[0]
    rotulo = "POSITIVO" if resultado["label"] == "POSITIVE" else "NEGATIVO"
    return rotulo, round(float(resultado["score"]), 4)


# 2. COMPONENTE CUSTOMIZADO ACOPLADO À ESTEIRA DO SPACY
@Language.component("analisador_sentimento_contextual")
def componente_sentimento_contextual(doc):
    for sentenca in doc.sents:
        texto = sentenca.text.strip()
        if not texto:
            continue
        rotulo, score = classificar_polaridade_frase(texto)
        for token in sentenca:
            if len(token.text) > 3 and token.pos_ in ("NOUN", "VERB", "ADJ"):
                token._.sentimento_contexto = rotulo
                token._.score_contexto = score
    return doc


def coletar_perguntas_stackoverflow(tag, termo_busca, limite=25):
    url = "https://api.stackexchange.com/2.3/search/advanced"
    parametros = {
        "order": "desc",
        "sort": "votes",
        "q": termo_busca,
        "tagged": tag,
        "site": "stackoverflow",
        "pagesize": limite,
        "filter": "withbody",
    }
    headers = {"User-Agent": "ProjetoAcademicoPLN/1.0"}

    print(f"[*] A recolher dados da API para '{tag}' ({termo_busca})...")
    try:
        resposta = requests.get(url, params=parametros, headers=headers, timeout=10)
        resposta.raise_for_status()
        perguntas = resposta.json().get("items", [])
        print(f"[*] Recolha concluída: {len(perguntas)} perguntas obtidas.")
        return perguntas
    except requests.exceptions.RequestException as e:
        print(f"[!] Erro na requisição à API: {e}")
        return []


def guardar_dados_json(dados, nome_ficheiro):
    if not dados:
        return False
    try:
        with open(nome_ficheiro, "w", encoding="utf-8") as ficheiro:
            json.dump(dados, ficheiro, ensure_ascii=False, indent=4)
        return True
    except IOError as e:
        print(f"[!] Erro ao guardar JSON: {e}")
        return False


def limpar_texto_html(texto_bruto):
    if not texto_bruto:
        return ""
    texto_decodificado = html.unescape(texto_bruto)
    sem_blocos = re.sub(r"<pre><code>.*?</code></pre>", " ", texto_decodificado, flags=re.DOTALL)
    sem_inline = re.sub(r"<code>.*?</code>", " ", sem_blocos)
    sem_tags = re.sub(r"<[^>]+>", " ", sem_inline)
    return re.sub(r"\s+", " ", sem_tags).strip()


def calcular_similaridade_cosseno(vetor_a, vetor_b):
    norma_a = np.linalg.norm(vetor_a)
    norma_b = np.linalg.norm(vetor_b)
    if norma_a == 0 or norma_b == 0:
        return 0.0
    return float(np.dot(vetor_a, vetor_b) / (norma_a * norma_b))


def obter_vetor_contextual_palavra(frase, palavra_alvo):
    """Extrai o embedding contextual (hidden state) de uma palavra na frase usando DistilBERT."""
    inputs = tokenizer_bert(frase, return_tensors="pt", truncation=True, max_length=512)
    tokens_bert = tokenizer_bert.convert_ids_to_tokens(inputs["input_ids"][0])

    alvo_lower = palavra_alvo.lower()
    indices = [
        i for i, tok in enumerate(tokens_bert)
        if tok.replace("##", "") in alvo_lower and tok not in ("[CLS]", "[SEP]")
    ]

    if not indices:
        return None

    with torch.no_grad():
        outputs = modelo_bert(**inputs)
        hidden_states = outputs.last_hidden_state[0]

    vetor_medio = hidden_states[indices].mean(dim=0).numpy()
    return vetor_medio


def executar_pipeline_etapa2(caminho_ficheiro):
    if not os.path.exists(caminho_ficheiro):
        print(f"[!] Ficheiro '{caminho_ficheiro}' não encontrado.")
        return

    print(f"[*] A carregar dados do ficheiro '{caminho_ficheiro}'...")
    with open(caminho_ficheiro, "r", encoding="utf-8") as ficheiro:
        dados = json.load(ficheiro)

    print("[*] A carregar modelo spaCy com embeddings (en_core_web_md)...")
    try:
        nlp = spacy.load("en_core_web_md")
    except OSError:
        print("[!] Execute no terminal: python -m spacy download en_core_web_md")
        return

    if "analisador_sentimento_contextual" not in nlp.pipe_names:
        nlp.add_pipe("analisador_sentimento_contextual", last=True)

    print(f"[*] Pipeline ativo do spaCy: {nlp.pipe_names}")
    print(f"[*] A processar {len(dados)} perguntas através do pipeline integrado...")

    ocorrencias_palavras = defaultdict(list)
    vetores_estaticos = {}

    for item in dados:
        titulo = html.unescape(item.get("title", ""))
        corpo_limpo = limpar_texto_html(item.get("body", ""))
        texto_completo = f"{titulo}. {corpo_limpo}"
        doc = nlp(texto_completo)

        for token in doc:
            palavra = token.text.lower()
            if (
                token.is_alpha
                and not token.is_stop
                and len(palavra) > 3
                and token.pos_ in ("NOUN", "VERB", "ADJ")
                and token.has_vector
            ):
                vetores_estaticos[palavra] = token.vector
                frase = token.sent.text.strip()
                ocorrencias_palavras[palavra].append({
                    "frase": frase,
                    "sentimento": token._.sentimento_contexto,
                    "score": token._.score_contexto,
                })

    # --- 1. PALAVRAS DIFERENTES COM SENTIDOS SEMELHANTES ---
    print("\n" + "=" * 80)
    print("1. PALAVRAS DIFERENTES COM SENTIDOS SEMELHANTES (E SENTIMENTO NO CONTEXTO)")
    print("=" * 80)

    palavras_unicas = list(vetores_estaticos.keys())
    pares_similares = []

    for i in range(len(palavras_unicas)):
        for j in range(i + 1, len(palavras_unicas)):
            p1, p2 = palavras_unicas[i], palavras_unicas[j]
            sim = calcular_similaridade_cosseno(vetores_estaticos[p1], vetores_estaticos[p2])
            if 0.75 <= sim < 0.99:
                pares_similares.append((sim, p1, p2))

    pares_similares.sort(reverse=True, key=lambda x: x[0])

    for sim, p1, p2 in pares_similares[:4]:
        ex1 = ocorrencias_palavras[p1][0]
        ex2 = ocorrencias_palavras[p2][0]
        print(f" -> '{p1.upper()}' <---> '{p2.upper()}' | Similaridade de Cosseno: {sim:.4f}")
        print(f"   - '{p1}' [{ex1['sentimento']} - {ex1['score']*100:.1f}%]: \"{ex1['frase'][:100]}...\"")
        print(f"   - '{p2}' [{ex2['sentimento']} - {ex2['score']*100:.1f}%]: \"{ex2['frase'][:100]}...\"\n")

    # --- 2. PALAVRAS IGUAIS COM SENTIDOS DIFERENTES (POLISSEMIA) ---
    print("=" * 80)
    print("2. PALAVRAS IGUAIS COM SENTIDOS DIFERENTES (POLISSEMIA E SENTIMENTO)")
    print("=" * 80)

    melhor_polissemia = None
    menor_similaridade = 1.0

    for palavra, usos in ocorrencias_palavras.items():
        frases_unicas = {u["frase"]: u for u in usos}
        lista_usos = list(frases_unicas.values())
        if len(lista_usos) < 2:
            continue

        uso_a, uso_b = lista_usos[0], lista_usos[1]
        vet_a = obter_vetor_contextual_palavra(uso_a["frase"], palavra)
        vet_b = obter_vetor_contextual_palavra(uso_b["frase"], palavra)

        if vet_a is not None and vet_b is not None:
            sim_ctx = calcular_similaridade_cosseno(vet_a, vet_b)
            if sim_ctx < menor_similaridade:
                menor_similaridade = sim_ctx
                melhor_polissemia = (palavra, sim_ctx, uso_a, uso_b)

    if melhor_polissemia:
        palavra, sim_ctx, uso_a, uso_b = melhor_polissemia
        print(f" Palavra analisada: '{palavra.upper()}' (Similaridade Contextual: {sim_ctx:.4f})")
        print(f"   - Contexto A [{uso_a['sentimento']} - {uso_a['score']*100:.1f}%]: \"{uso_a['frase'][:120]}\"")
        print(f"   - Contexto B [{uso_b['sentimento']} - {uso_b['score']*100:.1f}%]: \"{uso_b['frase'][:120]}\"")
    else:
        print(" [!] Não foram encontradas ocorrências suficientes para análise de polissemia.")

    print("=" * 80)


def main():
    tag_alvo = "python"
    termos_pesquisa = "exception OR error"
    ficheiro_json = "dados_stackoverflow_etapa2.json"

    print("=== INÍCIO DA ETAPA 2: SEMÂNTICA E SENTIMENTO CONTEXTUAL ===")
    dados = coletar_perguntas_stackoverflow(tag_alvo, termos_pesquisa, limite=25)

    # Usa os dados novos da API ou recorre ao cache local se a API falhar
    if guardar_dados_json(dados, ficheiro_json) or os.path.exists(ficheiro_json):
        executar_pipeline_etapa2(ficheiro_json)
    else:
        print("[!] Sem dados disponíveis para processamento.")

    print("=== FIM DA EXECUÇÃO ===")


if __name__ == "__main__":
    main()