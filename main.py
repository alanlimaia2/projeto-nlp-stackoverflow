

import requests
import json
import re
import spacy
from collections import Counter
import os


def coletar_perguntas_stackoverflow(tag, termo_busca, limite=50):

    url = "https://api.stackexchange.com/2.3/search/advanced"

    parametros = {
        "order": "desc",
        "sort": "votes",
        "q": termo_busca,
        "tagged": tag,
        "site": "stackoverflow",
        "pagesize": limite,
        "filter": "withbody"
    }

    print(f"[*] A recolher dados para a tag '{tag}' com os termos '{termo_busca}'...")

    try:
        resposta = requests.get(url, params=parametros)
        resposta.raise_for_status()
        dados = resposta.json()
        perguntas = dados.get("items", [])
        print(f"[*] Recolha concluída. {len(perguntas)} perguntas encontradas.")
        return perguntas
    except requests.exceptions.RequestException as e:
        print(f"[!] Erro na requisição à API: {e}")
        return []


def guardar_dados_json(dados, nome_ficheiro):

    if not dados:
        print("[!] Nenhum dado para guardar.")
        return False

    try:
        with open(nome_ficheiro, "w", encoding="utf-8") as ficheiro:
            json.dump(dados, ficheiro, ensure_ascii=False, indent=4)
        print(f"[*] Dados guardados com sucesso em '{nome_ficheiro}'.")
        return True
    except IOError as e:
        print(f"[!] Erro ao guardar o ficheiro: {e}")
        return False


def limpar_texto_html(texto_bruto):

    if not texto_bruto:
        return ""


    texto_sem_codigo = re.sub(r'<pre><code>.*?</code></pre>', ' ', texto_bruto, flags=re.DOTALL)


    texto_sem_inline = re.sub(r'<code>.*?</code>', ' ', texto_sem_codigo)


    texto_limpo = re.sub(r'<[^>]+>', ' ', texto_sem_inline)


    texto_final = re.sub(r'\s+', ' ', texto_limpo).strip()

    return texto_final


def analisar_textos_com_spacy(caminho_ficheiro):

    if not os.path.exists(caminho_ficheiro):
        print(f"[!] Ficheiro '{caminho_ficheiro}' não encontrado.")
        return

    print("[*] A carregar o modelo de linguagem en_core_web_sm do spaCy...")
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        print("[!] Modelo spaCy não encontrado. Execute: python -m spacy download en_core_web_sm")
        return

    with open(caminho_ficheiro, "r", encoding="utf-8") as ficheiro:
        dados = json.load(ficheiro)

    palavras_chave = []
    print(f"[*] A processar texto e extrair entidades de {len(dados)} perguntas...")

    for item in dados:
        titulo = item.get("title", "")
        corpo_html = item.get("body", "")


        corpo_limpo = limpar_texto_html(corpo_html)
        texto_completo = f"{titulo}. {corpo_limpo}"


        doc = nlp(texto_completo)

        for token in doc:

            if not token.is_stop and not token.is_punct and token.pos_ in ["NOUN", "ADJ"]:
                lema = token.lemma_.lower()
                if len(lema) > 2:
                    palavras_chave.append(lema)

    contagem_termos = Counter(palavras_chave)
    print("\n" + "=" * 50)
    print(" RESULTADOS DA ANÁLISE DE PLN")
    print("=" * 50)
    print("Os 20 termos mais frequentes nos problemas de Python:")
    for termo, frequencia in contagem_termos.most_common(20):
        print(f" -> {termo}: {frequencia} ocorrências")
    print("=" * 50)


def main():
    
    tag_alvo = "python"
    termos_pesquisa = "exception OR error"
    ficheiro_json = "dados_stackoverflow.json"

    print("=== INÍCIO DA ETAPA 1 ===")


    dados = coletar_perguntas_stackoverflow(tag_alvo, termos_pesquisa, limite=50)


    sucesso = guardar_dados_json(dados, ficheiro_json)


    if sucesso:
        analisar_textos_com_spacy(ficheiro_json)

    print("=== FIM DA ETAPA 1 ===")


if __name__ == "__main__":
    main()