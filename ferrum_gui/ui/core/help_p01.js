// Help data part 01 of the HELP table (see help.js for the entry format). DATA only.
"use strict";
(function (global) {
  const kit = typeof module !== "undefined" && module.exports ? require("./help_kit.js") : global.FerrumHelpKit;
  const { browse, tab } = kit;
  kit.add({
    // ── Datasets ──────────────────────────────────────────────────────────
    dsDestDir: {
      title: "Download folder",
      what: "The folder on your computer where the catalog, HuggingFace and Kaggle downloads are saved. It is created if it does not exist.",
      how: "Type a folder path or use Browse. After a download finishes, the 'or local file' field below is filled with the new file so you can load it with one click. Downloads go to a temporary .part file first and are renamed only when complete, so a broken connection never leaves a half file.",
      beginner: "A dataset is just a big text file the model learns from. You need somewhere to keep it; pick any folder you can write to, for example a 'datasets' folder in your home directory.",
    },
    dsHfRepo: {
      title: "HuggingFace repo",
      what: "The name of a dataset repository on huggingface.co, written owner/name, for example roneneldan/TinyStories.",
      how: "Together with the File field it forms the download address https://huggingface.co/datasets/OWNER/NAME/resolve/main/FILE. Only the single file you name is downloaded (up to 512 MiB), never the whole repository.",
      beginner: "HuggingFace is a website that hosts free datasets and models. Open a dataset's page, copy its name from the top (owner/name), then look in its 'Files' tab for the exact file name to type in the next box.",
    },
    dsHfFile: {
      title: "HuggingFace file",
      what: "The exact name of one file inside the HuggingFace repository, for example TinyStories-valid.txt.",
      how: "It must match the name in the repo's Files tab, including capital letters. Plain text files (.txt) can go straight to Clean; other formats (CSV, JSON, parquet) are downloaded as they are and need converting to text first.",
      beginner: "Datasets are often split into several files, such as a training file and a smaller validation file. Pick a small one first (a few MB) to try the pipeline quickly on a CPU.",
    },
    dsHfToken: {
      title: "HuggingFace token (gated repos)",
      what: "An optional access token for repositories that ask you to accept terms before downloading. Leave it empty for public datasets.",
      how: "If empty, Ferrum uses the HF_TOKEN environment variable when it is set. The token is sent to huggingface.co as an authorization header for that one download and is not saved by Ferrum.",
      beginner: "A token is like a password for an app. You create one in your HuggingFace account settings. Treat it as secret: do not share screenshots that show it.",
    },
    dsKgRepo: {
      title: "Kaggle owner/slug",
      what: "The Kaggle dataset to fetch from, written owner/dataset-name (the last two parts of its Kaggle web address).",
      how: "Kaggle needs credentials: set the KAGGLE_USERNAME and KAGGLE_KEY environment variables, or place kaggle.json in ~/.kaggle/. Only the single file named in the next field is downloaded.",
      beginner: "Kaggle is a data-science site with thousands of datasets. You need a free account and an API key (Account page, 'Create New Token') before downloads work.",
    },
    dsKgFile: {
      title: "Kaggle file",
      what: "The exact file name inside the Kaggle dataset, for example data.csv.",
      how: "Copy it from the dataset's Data tab. The file is saved into the download folder unchanged; a CSV is not text a language model can use directly, so pick a text file when you can.",
      beginner: "Language models learn from plain text. If the file is a table (CSV), you would first extract the text column with another tool.",
    },
    dsUrl: {
      title: "Source URL",
      what: "A web address (http:// or https://) of a plain text file to download, such as a Project Gutenberg book.",
      how: "Press Download to fetch it. The text is decoded as UTF-8 (unreadable bytes are replaced) and shown in the Raw text box. Connections time out after 15 seconds to connect and 30 seconds without data, and the file is cut off at the Max MB limit next to it.",
      beginner: "Project Gutenberg offers thousands of free books as .txt files, a classic first training text. Make sure the address ends in .txt and opens as plain text in your browser.",
    },
    dsMaxMb: {
      title: "Max MB",
      what: "The largest download in megabytes that the Download button will accept. The default is 8.",
      how: "Anything beyond this limit is simply not read, so a big file is truncated rather than rejected. A larger limit means longer downloads, more memory while cleaning, and longer training later.",
      beginner: "One megabyte is roughly a million characters, about a thousand pages of text. A few MB is plenty for a first small model; more text usually gives a better model but takes proportionally longer to train.",
    },
    dsFile: {
      title: "Local file",
      what: "The path of a text file already on your computer that you want to use as training text.",
      how: "Press Load file to read it (up to 16 MiB) into the Raw text box. Devices and folders are refused; the text is decoded as UTF-8 and bad bytes are replaced. This field is filled automatically after a catalog, HuggingFace or Kaggle download.",
      beginner: "If you already have a text file, use this instead of downloading. Any plain text works: stories, documentation, chat logs, code. The model will imitate whatever you give it.",
    },
    dsRaw: {
      title: "Raw text",
      what: "The unprocessed text. It fills automatically from a download or a loaded file, and you can also paste or type text straight into it.",
      how: "Clean and preview reads this box, applies the cleaning options and shows the result below. Your edits here are used as they are, so you can remove junk by hand first.",
      beginner: "Raw means 'not cleaned yet'. Real-world text has page headers, odd symbols and blank lines that waste the model's limited capacity, which is why a cleaning step exists.",
    },
    optGutenberg: {
      title: "Strip Project Gutenberg boilerplate",
      what: "Keeps only the book text between the START and END markers that Project Gutenberg puts in its files, dropping the legal header and footer.",
      how: "If the markers are not found the text passes through unchanged. It also joins several books in one file. Turn it off for any text that is not from Gutenberg; it does no harm there but is pointless.",
      beginner: "Gutenberg files start with pages of license text. Left in, a small model would learn to write license text, so it is better removed.",
    },
    optCollapse: {
      title: "Collapse blank lines and trailing spaces",
      what: "Trims spaces at the end of lines and squeezes long runs of blank lines down to a small number.",
      how: "Makes the text more regular so the model does not spend capacity predicting layout noise. Line breaks inside paragraphs are kept.",
      beginner: "To a model, every space and newline is a character it has to learn to predict. Fewer pointless ones means more effort goes to real words.",
    },
    optPunct: {
      title: "Normalize smart punctuation to ASCII",
      what: "Replaces curly quotes, long dashes, non-breaking spaces, bullets and similar look-alikes with plain keyboard characters.",
      how: "Shrinks the number of distinct characters. With a small vocabulary this matters, because every rare symbol takes a slot. Leave it on for English text; turn it off if the exact typography matters to you.",
      beginner: "A curly quote and a straight quote look almost the same to you but are different symbols to the computer. Merging them makes the model's job easier.",
    },
    optControl: {
      title: "Strip control characters",
      what: "Removes invisible control characters and zero-width marks (such as a byte-order mark) but keeps normal newlines and tabs.",
      how: "These characters are invisible to you but would still be learned as tokens. Removing them is almost always right; carriage returns are always removed whatever you choose.",
      beginner: "Some text carries hidden characters from copy-and-paste or old file formats. They never help a language model.",
    },
    optLower: {
      title: "Lowercase",
      what: "Converts all text to lowercase before training.",
      how: "Shrinks the vocabulary (no separate 'The' and 'the'), which helps tiny models and character-level models. The cost is that generated text will be all lowercase.",
      beginner: "Vocabulary means the set of distinct pieces the model knows. Lowercasing roughly halves the letters it must learn, a useful trick when the model and data are small.",
    },
  });
})(typeof window !== "undefined" ? window : globalThis);
