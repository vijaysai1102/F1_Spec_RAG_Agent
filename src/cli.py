import argparse

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.rule import Rule

from rag_agent import F1RAGAgent
from regulations import APP_NAME, DEFAULT_SEASON, RULEBOOKS, source_title, source_url

console = Console()

def run_cli(season: int = DEFAULT_SEASON):
    console.print(Panel.fit(
        f"[bold red]{APP_NAME}[/bold red]\n"
        f"Default season: {season}. Mention 2026 or 2027 to select a season, or both to compare.",
        title="Welcome", border_style="red"
    ))
    agent = F1RAGAgent()

    while True:
        try:
            question = console.input("\n[bold cyan]Ask a question (or 'exit' to quit): [/bold cyan]")
            
            if question.lower() in ["exit", "quit", "q"]:
                console.print("[green]Goodbye![/green]")
                break
            
            if not question.strip():
                continue

            with console.status("[bold green]Analyzing regulations and generating answer...[/bold green]"):
                response = agent.query(question, season=season)
            
            console.print("\n", Rule(title="[bold yellow]Answer[/bold yellow]", style="yellow"))
            console.print(Markdown(response["answer"]))
            
            if response["context"]:
                console.print("\n", Rule(title="[bold blue]Source Context[/bold blue]", style="blue"))
                for doc in response["context"][:3]:
                    console.print(source_title(doc.metadata), style="bold blue")
                    console.print(source_url(doc.metadata), soft_wrap=True, markup=False)
                    console.print(doc.page_content[:300], style="italic", markup=False)

            if response.get("skill_active"):
                console.print("\n", Rule(title="[bold magenta]Live Web Sources[/bold magenta]", style="magenta"))
                if response.get("skill_error"):
                    console.print(f"[yellow]{response['skill_error']}[/yellow]")
                elif not response.get("web_sources"):
                    console.print("[yellow]No live web snippets were returned for this question.[/yellow]")
                else:
                    for i, source in enumerate(response["web_sources"], start=1):
                        console.print(f"[bold magenta]{i}. {source['title']}[/bold magenta]")
                        console.print(source["url"])
                        console.print(f"[italic]{source['snippet']}[/italic]")
                        console.print("-" * 20)

        except (EOFError, KeyboardInterrupt):
            console.print("\n[green]Goodbye![/green]")
            break
        except Exception as e:
            console.print(f"[red]An error occurred: {e}[/red]")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=APP_NAME)
    parser.add_argument("--season", type=int, choices=RULEBOOKS, default=DEFAULT_SEASON)
    run_cli(parser.parse_args().season)
