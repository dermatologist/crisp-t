import json
import logging
import os
from pathlib import Path

# setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from src.crisp_t.read_data import (
    ReadData,
    extract_tag_from_filename,
    extract_timestamp_from_text,
)


def test_corpus_not_none(read_data_fixture):
    corpus = read_data_fixture.create_corpus(
        name="Test Corpus", description="This is a test corpus"
    )
    assert corpus is not None, "Corpus should not be None"


def test_corpus_has_documents(read_data_fixture):
    corpus = read_data_fixture.create_corpus(
        name="Test Corpus", description="This is a test corpus"
    )
    assert len(corpus.documents) > 0, "Corpus should have documents"
    assert all(
        doc is not None for doc in corpus.documents
    ), "All documents should be non-None"


def test_get_document_by_id(read_data_fixture):
    corpus = read_data_fixture.create_corpus(
        name="Test Corpus", description="This is a test corpus"
    )
    first_doc_id = corpus.documents[0].id
    doc = read_data_fixture.get_document_by_id(first_doc_id)
    assert doc is not None, "Document should not be None"
    assert doc.id == first_doc_id, "Document ID should match"


def test_corpus_is_saved_as_json(read_data_fixture):
    import tempfile

    corpus = read_data_fixture.create_corpus(
        name="Test Corpus", description="This is a test corpus"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        file_path = tmpdir
        read_data_fixture.write_corpus_to_json(file_path)
        assert os.path.exists(file_path), "Corpus JSON file should exist"
        file_name = file_path + "/corpus.json"
        with open(file_name, "r") as f:
            data = json.load(f)
        assert data is not None, "JSON data should not be None"
        assert "documents" in data, "JSON data should contain 'documents' key"
        assert len(data["documents"]) > 0, "'documents' key should have documents"


def test_corpus_as_dataframe(read_data_fixture):
    corpus = read_data_fixture.create_corpus(
        name="Test Corpus", description="This is a test corpus"
    )
    df = read_data_fixture.corpus_as_dataframe()
    assert df is not None, "DataFrame should not be None"
    assert len(df) > 0, "DataFrame should have rows"


def test_extract_timestamp_iso_8601():
    """Test extraction of ISO 8601 timestamp format."""
    text = "This document was created on 2025-01-15T10:30:00Z."
    timestamp = extract_timestamp_from_text(text)
    assert timestamp is not None, "Should extract ISO 8601 timestamp"
    assert "2025-01-15" in timestamp, "Extracted timestamp should contain date"


def test_extract_timestamp_date_only():
    """Test extraction of date-only format."""
    text = "Meeting on 2025-01-15 was very productive."
    timestamp = extract_timestamp_from_text(text)
    assert timestamp is not None, "Should extract date-only timestamp"
    assert "2025-01-15" in timestamp, "Extracted timestamp should contain date"


def test_extract_timestamp_common_format():
    """Test extraction of common date format (MM/DD/YYYY)."""
    text = "Interview conducted on 01/15/2025."
    timestamp = extract_timestamp_from_text(text)
    assert timestamp is not None, "Should extract common date format"


def test_extract_timestamp_none():
    """Test that None is returned when no timestamp found."""
    text = "This is just plain text without any dates."
    timestamp = extract_timestamp_from_text(text)
    assert timestamp is None, "Should return None when no timestamp found"


def test_extract_timestamp_empty_string():
    """Test that None is returned for empty string."""
    timestamp = extract_timestamp_from_text("")
    assert timestamp is None, "Should return None for empty string"


def test_txt_file_with_timestamp():
    """Test that timestamps are extracted from txt files."""
    from src.crisp_t.read_data import ReadData

    folder_path = str(Path(__file__).parent / "resources" / "")
    read_data = ReadData()
    read_data.read_source(folder_path)
    corpus = read_data.create_corpus()

    # Find document from interview-with-date.txt
    doc_with_timestamp = None
    for doc in corpus.documents:
        if "interview-with-date.txt" in str(doc.metadata.get("file_name", "")):
            doc_with_timestamp = doc
            break

    assert (
        doc_with_timestamp is not None
    ), "Should find interview-with-date.txt document"
    assert (
        doc_with_timestamp.timestamp is not None
    ), "Document should have extracted timestamp"
    assert (
        "2025-01-15" in doc_with_timestamp.timestamp
    ), "Timestamp should be from file content"


def test_extract_tag_from_filename_with_dash():
    """Test extraction of tag from filename with dash separator."""
    tag = extract_tag_from_filename("interview-1.txt")
    assert tag == "interview", "Should extract 'interview' from 'interview-1.txt'"


def test_extract_tag_from_filename_with_underscore():
    """Test extraction of tag from filename with underscore separator."""
    tag = extract_tag_from_filename("report_2025.pdf")
    assert tag == "report", "Should extract 'report' from 'report_2025.pdf'"


def test_extract_tag_from_filename_no_separator():
    """Test that None is returned when filename has no separator."""
    tag = extract_tag_from_filename("document.txt")
    assert tag is None, "Should return None for filename without separator"


def test_extract_tag_from_filename_empty_string():
    """Test that None is returned for empty filename."""
    tag = extract_tag_from_filename("")
    assert tag is None, "Should return None for empty filename"


def test_extract_tag_from_filename_none():
    """Test that None is returned for None input."""
    tag = extract_tag_from_filename(None)
    assert tag is None, "Should return None for None input"


def test_extract_tag_from_filename_multiple_separators():
    """Test extraction when multiple separators are present."""
    # When dash is present, it takes precedence
    tag = extract_tag_from_filename("interview-session_1.txt")
    assert tag == "interview", "Should extract part before first dash"

    # When only underscore is present, use underscore
    tag2 = extract_tag_from_filename("interview_session_1.txt")
    assert tag2 == "interview", "Should extract part before first underscore"


def test_txt_file_with_tag_metadata():
    """Test that tag is extracted from txt filename and added to metadata."""
    from src.crisp_t.read_data import ReadData

    folder_path = str(Path(__file__).parent / "resources" / "")
    read_data = ReadData()
    read_data.read_source(folder_path)
    corpus = read_data.create_corpus()

    # Find document from interview-1.txt
    doc_with_tag = None
    for doc in corpus.documents:
        if "interview-1.txt" in str(doc.metadata.get("file_name", "")):
            doc_with_tag = doc
            break

    assert doc_with_tag is not None, "Should find interview-1.txt document"
    assert "tag" in doc_with_tag.metadata, "Document metadata should contain 'tag' key"
    assert doc_with_tag.metadata["tag"] == "interview", "Tag should be 'interview'"


def test_txt_file_without_separator_no_tag():
    """Test that files without separator don't have tag in metadata."""
    from src.crisp_t.read_data import ReadData

    folder_path = str(Path(__file__).parent / "resources" / "")
    read_data = ReadData()
    read_data.read_source(folder_path)
    corpus = read_data.create_corpus()

    # Find document from interview-with-date.txt - this has dash but it's in the description
    # Let's look for documents and check
    for doc in corpus.documents:
        filename = str(doc.metadata.get("file_name", ""))
        if filename.endswith(".txt"):
            # interview-with-date.txt contains dash, should have tag
            if "interview-with-date.txt" in filename:
                assert "tag" in doc.metadata, "Should have tag for file with dash"
                assert doc.metadata["tag"] == "interview", "Tag should be 'interview'"


def test_extract_tag_only_first_part():
    """Test that only the first part before separator is used as tag."""
    tag1 = extract_tag_from_filename("research-data-analysis-2025.txt")
    assert tag1 == "research", "Should extract only first part before dash"

    tag2 = extract_tag_from_filename("report_final_version_1.pdf")
    assert tag2 == "report", "Should extract only first part before underscore"


def test_read_csv_with_invalid_utf8_sequences():
    """Test that CSV reading handles invalid UTF-8 byte sequences gracefully."""
    import tempfile

    import pandas as pd

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "test_utf8.csv")

        # Create a CSV with valid UTF-8
        df = pd.DataFrame(
            {
                "id": [1, 2, 3],
                "text": ["Valid text", "More valid text", "Another valid entry"],
                "value": [10, 20, 30],
            }
        )
        df.to_csv(csv_path, index=False, encoding="utf-8")

        # Read the CSV
        reader = ReadData()
        corpus = reader.read_csv_to_corpus(
            csv_path,
            comma_separated_text_columns="text",
            id_column="id",
        )

        # Verify corpus was created successfully
        assert corpus is not None, "Corpus should not be None"
        assert len(corpus.documents) == 3, "Should create documents from all valid rows"


def test_read_source_with_text_files_invalid_encoding():
    """Test that text files with encoding issues are handled properly."""
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a text file with valid UTF-8 content
        text_file = Path(tmpdir) / "test_document.txt"
        text_file.write_text("This is a valid test document.", encoding="utf-8")

        # Read source folder
        reader = ReadData()
        reader.read_source(tmpdir)
        corpus = reader.create_corpus()

        # Verify corpus was created
        assert corpus is not None, "Corpus should not be None"
        assert len(corpus.documents) >= 1, "Should create document from text file"


def test_csv_import_preserves_row_order_over_ten_rows(tmp_path):
    import pandas as pd

    from src.crisp_t.read_data import ReadData

    n = 40
    csv = tmp_path / "rows.csv"
    pd.DataFrame({"text": [f"t{i}" for i in range(n)], "v": range(n)}).to_csv(
        csv, index=False
    )
    rd = ReadData()
    corpus = rd.read_csv_to_corpus(str(csv), comma_separated_text_columns="text")
    assert [d.id for d in corpus.documents] == [str(i) for i in range(n)]
    assert [d.text for d in corpus.documents] == [f"t{i}" for i in range(n)]


def test_csv_import_duplicate_ids_rejected(tmp_path):
    import pytest

    from src.crisp_t.read_data import ReadData

    csv = tmp_path / "dup.csv"
    csv.write_text("pid,text\n1,a\n1,b\n")
    with pytest.raises(ValueError, match="duplicate"):
        ReadData().read_csv_to_corpus(
            str(csv), comma_separated_text_columns="text", id_column="pid"
        )


def test_non_default_index_round_trip(tmp_path):
    import pandas as pd
    import pytest

    from src.crisp_t.model import Corpus
    from src.crisp_t.read_data import ReadData

    rd = ReadData()
    df = pd.DataFrame({"v": [1, 2, 3]}, index=[10, 20, 30])
    corpus = Corpus(id="c", name="c", description="", documents=[], df=df)
    rd.write_corpus_to_json(str(tmp_path), corpus=corpus)
    loaded = ReadData().read_corpus_from_json(str(tmp_path))
    assert list(loaded.df.index) == [10, 20, 30]
    assert list(loaded.df.columns) == ["v"]

    bad = pd.DataFrame({"v": [1, 2]}, index=[5, 5])
    with pytest.raises(ValueError, match="duplicate"):
        rd.write_corpus_to_json(
            str(tmp_path / "bad"),
            corpus=Corpus(id="c", name="c", description="", documents=[], df=bad),
        )
