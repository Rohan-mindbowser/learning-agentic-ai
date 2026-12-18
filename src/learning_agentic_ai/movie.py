"""Fetch movie details as STRUCTURED OUTPUT using Pydantic.

Instead of getting a blob of text back, we force the model to return
data that matches an exact schema — so we get a typed Python object
with .title, .year, etc. that we can use programmatically.

Run with:
    uv run movie                    # uses the default movie
    uv run movie "The Dark Knight"  # pass any movie title
"""

import sys 

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field

load_dotenv()


# ─────────────────────────────────────────────────────────────────────
# The schema. This Pydantic model is the "shape" we want back.
#
# Each Field(description=...) is a hint the model reads to know what to
# put in that field. The type (str / int / float) is enforced — the
# model's answer is parsed and validated against these types.
# ─────────────────────────────────────────────────────────────────────
class Movie(BaseModel):
    """Details about a movie."""

    title: str = Field(description="The title of the movie")
    year: int = Field(description="The year the movie was released")
    director: str = Field(description="The name of the movie's director")
    rating: float = Field(description="The IMDb rating out of 10")


def main() -> None:
    movie_name = sys.argv[1] if len(sys.argv) > 1 else "Inception"

    model = init_chat_model("groq:openai/gpt-oss-20b", temperature=0)

    print(model.profile)

    # with_structured_output() wraps the model so that instead of free
    # text, it returns a validated `Movie` instance. Under the hood it
    # tells the model to produce JSON matching the Movie schema.
    structured_model = model.with_structured_output(Movie)

    movie: Movie = structured_model.invoke(
        f"Give me the details for the movie '{movie_name}'."
    )

    # `movie` is now a real typed object — not a string.
    print(f"Title:    {movie.title}")
    print(f"Year:     {movie.year}")
    print(f"Director: {movie.director}")
    print(f"Rating:   {movie.rating}")
