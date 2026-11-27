import networkx as nx
import matplotlib.pyplot as plt


def criar_mapa_semantico():
    # Cria o objeto do grafo
    G = nx.Graph()

    # --- DEFINIÇÃO DOS NÓS ---
    # Nó Central
    G.add_node("Exceções Python", tipo="raiz", cor="#4f46e5")  # Indigo

    # Ramos Principais
    G.add_node("Similaridade (Ações)", tipo="ramo", cor="#3b82f6")  # Azul
    G.add_node("Polissemia", tipo="ramo", cor="#3b82f6")  # Azul

    # Nós de Palavras (Sentimento Negativo -> Vermelho)
    palavras_negativas = [
        ("START\n(Neg: 98.5%)", "Similaridade (Ações)"),
        ("RECEIVE\n(Neg: 98.2%)", "Similaridade (Ações)"),
        ("BORROW\n(Neg: 99.5%)", "Similaridade (Ações)"),
        ("WORKING\n(Neg: 91.5%)", "Similaridade (Ações)"),
        ("ASK\n(Neg: 99.5%)", "Similaridade (Ações)")
    ]

    for no, origem in palavras_negativas:
        G.add_node(no, tipo="negativo", cor="#ef4444")  # Vermelho
        G.add_edge(origem, no, peso="~90.2%")

    # Nós de Polissemia (Sentimento Positivo -> Verde)
    G.add_node("CAPTURING", tipo="neutro", cor="#f59e0b")  # Amarelo/Laranja
    G.add_node("Contexto A\nTerminal\n(Pos: 90.7%)", tipo="positivo", cor="#10b981")  # Verde
    G.add_node("Contexto B\nExceção\n(Pos: 96.3%)", tipo="positivo", cor="#10b981")  # Verde

    # --- DEFINIÇÃO DAS LIGAÇÕES (ARESTAS) ---
    G.add_edge("Exceções Python", "Similaridade (Ações)")
    G.add_edge("Exceções Python", "Polissemia")
    G.add_edge("Polissemia", "CAPTURING", peso="79.4%")
    G.add_edge("CAPTURING", "Contexto A\nTerminal\n(Pos: 90.7%)")
    G.add_edge("CAPTURING", "Contexto B\nExceção\n(Pos: 96.3%)")

    # --- CONFIGURAÇÃO VISUAL ---
    plt.figure(figsize=(14, 9), facecolor="#0f172a")  # Fundo Dark Mode
    ax = plt.gca()
    ax.set_facecolor('#0f172a')

    # Layout do Grafo (Distribuição espacial)
    pos = nx.spring_layout(G, seed=42, k=0.9)

    # Extrair as cores baseadas nos atributos dos nós
    cores_nos = [nx.get_node_attributes(G, 'cor').get(node, '#ffffff') for node in G.nodes()]

    # Desenhar os Nós
    nx.draw_networkx_nodes(G, pos,
                           node_color=cores_nos,
                           node_size=3500,
                           edgecolors="white",
                           linewidths=2)

    # Desenhar as Arestas (Linhas)
    nx.draw_networkx_edges(G, pos,
                           edge_color="#cbd5e1",
                           width=2,
                           alpha=0.6)

    # Desenhar os Textos (Labels)
    nx.draw_networkx_labels(G, pos,
                            font_size=9,
                            font_family="sans-serif",
                            font_color="white",
                            font_weight="bold")

    # Adicionar as percentagens (pesos) nas linhas
    edge_labels = nx.get_edge_attributes(G, 'peso')
    nx.draw_networkx_edge_labels(G, pos,
                                 edge_labels=edge_labels,
                                 font_color="#f8fafc",
                                 font_size=10,
                                 bbox=dict(facecolor="#1e293b", edgecolor="none", pad=3))

    # Configurar o Título e remover margens
    plt.title("Mapa Semântico: Erros Python (Stack Overflow)",
              color="#f8fafc",
              fontsize=18,
              fontweight="bold",
              pad=20)

    plt.axis("off")
    plt.tight_layout()

    # Salvar como imagem (para colocar nos slides)
    plt.savefig("mapa_semantico_ia.png", dpi=300, facecolor="#0f172a", bbox_inches='tight')
    print("[*] Imagem 'mapa_semantico_ia.png' gerada com sucesso!")

    # Mostrar na ecrã
    plt.show()


if __name__ == "__main__":
    criar_mapa_semantico()