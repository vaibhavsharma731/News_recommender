"""Print the owner-only worker B migration. Apply in one transaction like worker A."""
from pathlib import Path


def setup_sql():
    # Derive a second fixed-role function. No user-supplied SQL or role names.
    source = Path(__file__).with_name("setup_v2c_writer.sql").read_text(encoding="utf-8")
    if (source.count("newsrec_v2c_writer_") != 2 or source.count("rotate_writer(") != 3
            or source.count("public.newsrec_runs") != 1):
        raise RuntimeError("Review the writer migration template before provisioning worker B")
    return (source.replace("newsrec_v2c_writer_", "newsrec_v2c_writer_b_")
            .replace("rotate_writer(", "rotate_writer_b(")
            .replace("newsrec_runs", "newsrec_b_runs"))


if __name__ == "__main__":
    print(setup_sql())
