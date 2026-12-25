"""Run a complete MCP demo locally; no LLM or API key is needed."""

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client

BASE_DIR = Path(__file__).resolve().parent


def tool_json(result: types.CallToolResult) -> dict:
    """Read the SDK's JSON text representation and surface MCP tool errors."""
    text = "\n".join(
        item.text for item in result.content if isinstance(item, types.TextContent)
    )
    if result.isError:
        raise RuntimeError(text)
    return json.loads(text)


async def demo(features: list[float]) -> None:
    # Use this virtualenv's Python and absolute paths, even from another cwd.
    params = StdioServerParameters(
        command=sys.executable, args=[str(BASE_DIR / "server.py")]
    )
    # The SDK starts the server subprocess and cleans it up on exit.
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print("[1/5] MCP discovery")
            resources = await session.list_resources()
            tools = await session.list_tools()
            prompts = await session.list_prompts()
            print("  Resources:", ", ".join(str(r.uri) for r in resources.resources))
            print("  Tools:", ", ".join(t.name for t in tools.tools))
            print("  Prompts:", ", ".join(p.name for p in prompts.prompts))

            print("\n[2/5] Read model://metadata")
            resource = await session.read_resource("model://metadata")
            metadata = json.loads(
                next(c.text for c in resource.contents if isinstance(c, types.TextResourceContents))
            )
            print(f"  Model: {metadata['model']}")
            print(f"  Features ({metadata['feature_unit']}): {', '.join(metadata['features'])}")
            print(f"  Classes: {', '.join(metadata['classes'])}")

            print("\n[3/5] Call predict")
            arguments = dict(zip(metadata["features"], features))
            print("  Input:", json.dumps(arguments))
            prediction = tool_json(await session.call_tool("predict", arguments=arguments))
            print(f"  Prediction: {prediction['prediction']}")
            print(f"  Probability: {prediction['probability']:.2%}")
            probabilities = ", ".join(
                f"{name}={value:.2%}" for name, value in prediction["class_probabilities"].items()
            )
            print(f"  Class probabilities: {probabilities}")

            print("\n[4/5] Call get_model_metrics")
            metrics = tool_json(await session.call_tool("get_model_metrics", arguments={}))
            print(f"  Test accuracy: {metrics['accuracy']:.2%} ({metrics['test_samples']} test samples)")
            print(f"  Macro F1: {metrics['f1_macro']:.4f}")
            print(f"  Confusion matrix (class order above): {metrics['confusion_matrix']}")

            print("\n[5/5] Get analyze_prediction prompt")
            prompt = await session.get_prompt(
                "analyze_prediction", arguments={"prediction_json": json.dumps(prediction)}
            )
            for message in prompt.messages:
                if isinstance(message.content, types.TextContent):
                    print(message.content.text)
            print("\nDone. Prompt rendered locally; no LLM was called.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", nargs=4, type=float, default=[5.1, 3.5, 1.4, 0.2],
        metavar=("SEPAL_LENGTH", "SEPAL_WIDTH", "PETAL_LENGTH", "PETAL_WIDTH"),
        help="four positive, finite measurements in cm (default: 5.1 3.5 1.4 0.2)",
    )
    args = parser.parse_args()
    if any(not math.isfinite(value) or value <= 0 for value in args.features):
        parser.error("all features must be finite numbers greater than zero (cm)")
    if any(not (BASE_DIR / name).is_file() for name in ("model.joblib", "metrics.json")):
        parser.exit(1, "Missing model artifacts. Run python train.py first.\n")
    asyncio.run(demo(args.features))


if __name__ == "__main__":
    main()
