from flask import Flask, render_template, request
from household import graph_app

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None
    user_query = ""

    if request.method == "POST":

        user_query = request.form.get("product", "").strip()

        print("Received product:", user_query)

        if not user_query:
            error = "Please enter a household product."

        else:
            try:

                # IMPORTANT: Use user_query, not product
                initial_state = {
                    "user_query": user_query
                }

                print("Starting LangGraph workflow...")

                response = graph_app.invoke(initial_state)

                print("Workflow completed.")

                result = response.get(
                    "final_output",
                    "No final recommendation generated."
                )

                print("Final output:", result)

            except Exception as e:

                print("Workflow error:", str(e))

                error = f"Analysis failed: {str(e)}"

    return render_template(
        "index.html",
        result=result,
        error=error,
        user_query=user_query
    )


if __name__ == "__main__":
    app.run(debug=True)