from search import search_prompt
import sys

def main():
    chain = search_prompt()

    if not chain:
        print("Não foi possível iniciar o chat. Verifique os erros de inicialização.")
        return

    print("RAG CLI pronto. Digite sua pergunta e pressione Enter.")
    print("Para sair, digite ':q', 'exit' ou 'quit'.")

    try:
        while True:
            try:
                user_input = input("> ").strip()
            except EOFError:
                # Encerrar graciosamente em EOF (ex.: Ctrl+Z no Windows, pipe, etc.)
                print("\nEncerrando...")
                break

            if not user_input:
                continue

            if user_input.lower() in {":q", "exit", "quit"}:
                print("Encerrando...")
                break

            try:
                print(f"PERGUNTA: {user_input}")
                answer = chain(user_input)
            except Exception as err:
                answer = f"[chat] ERRO ao processar a pergunta: {err}"

            # Imprime a resposta e força flush para terminais que fazem buffering
            print(f"RESPOSTA: {answer}")
            sys.stdout.flush()
    except KeyboardInterrupt:
        print("\nEncerrando...")

if __name__ == "__main__":
    main()