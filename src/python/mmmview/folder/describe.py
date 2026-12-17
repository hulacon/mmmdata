"""One line on what each dataset folder holds, and the docs page about it.

Most folders say nothing about themselves, so this table does. Patterns match
the whole path below the dataset root; the first match wins. Add a row when a
folder is added to the dataset. Sessions are not here: their line comes from
``sessions.json``.
"""

import re

DOCS = "https://hulacon.github.io/mmmdata/doc/shared/"

_S, _SS = r"sub-\w+", r"sub-\w+/ses-\w+"
_FP, _MQ = r"derivatives/fmriprep(_\w+)?", r"derivatives/mriqc(_\w+)?"
_GS, _SF = r"derivatives/glmsingle_tb", r"derivatives/stimuli_features"
_VOICE = r"(echo|nova|onyx|shimmer)"

DESCRIBE = [
    (r"\.", "A densely sampled within-subject fMRI study of human memory: up to 30 sessions per participant.", "study-overview"),
    (_S, "Raw data for one participant, one folder per session.", "file-organization"),
    (f"{_SS}/func", "Functional runs: BOLD, its single-band reference, event timing, and physiological recordings.", "behav-physio"),
    (f"{_SS}/beh", "Responses from tasks done outside the scans, such as recognition judgments.", "behav-physio"),
    (f"{_SS}/fmap", "Spin-echo image pairs with opposite phase encoding, used to correct distortion in the BOLD runs.", "file-organization"),
    (f"{_SS}/anat", "T1- and T2-weighted anatomical scans, defaced.", "file-organization"),
    (f"{_SS}/dwi", "Diffusion-weighted scans.", "file-organization"),
    (r"phenotype", "Questionnaires and debriefing: imagery vividness (VVIQ) and the end-of-study debriefing.", "file-organization"),

    (r"stimuli", "Everything participants saw and heard.", "stimuli"),
    (r"stimuli/shared1000", "1,000 photographs from the Natural Scenes Dataset, with their COCO captions and annotations.", "stimuli-visual"),
    (r"stimuli/shared1000/images", "The 1,000 image files. Names give the image's shared index, then its NSD number.", "stimuli-visual"),
    (r"stimuli/twp1000", "1,000 words from the Toronto Word Pool, each spoken in four voices.", "stimuli-auditory"),
    (f"stimuli/twp1000/{_VOICE}", "The 1,000 words in this voice, one MP3 each. Each word was presented in only one of the four voices.", "stimuli-auditory"),
    (r"stimuli/movies", "60 short films for the naturalistic sessions, with recall cues and event annotations.", "stimuli-movies"),
    (r"stimuli/movies/movie_files", "The film clips as shown in the scanner.", "stimuli-movies"),
    (r"stimuli/movies/movie_cues", "The still image that cued recall of each film.", "stimuli-movies"),
    (r"stimuli/movies/movie_annotations", "Hand-annotated event descriptions, one spreadsheet per film.", "stimuli-movies"),
    (r"stimuli/movies/ses-19_encodes", "Native 16:9 encodes of the two films shown more than once.", "stimuli-movies"),
    (r"stimuli/prf", "Apertures and display movies for the population receptive field localizer.", "stimuli"),
    (r"stimuli/stimulus_registry", "The tables that link each stimulus identifier in the events files to its file.", "stimuli"),

    (r"derivatives", "Outputs computed from the raw data: preprocessing, quality metrics, model fits, and stimulus features.", "derivatives"),

    (_MQ, "Image quality metrics and a visual report for every scan.", "quality-assurance"),
    (f"{_MQ}/{_S}", "Image quality metrics for one participant, one folder per session.", "quality-assurance"),
    (f"{_MQ}/{_SS}/(func|anat|dwi)", "Image quality metrics, one JSON file per scan.", "quality-assurance"),
    (f"{_MQ}/{_S}/figures", "The pictures used by this participant's MRIQC reports.", "quality-assurance"),
    (f"{_MQ}/logs", "MRIQC's settings and logs for each time it ran.", "quality-assurance"),
    (f"{_MQ}/\\.bids_db", "An index MRIQC made for itself.", "quality-assurance"),

    (_FP, "Preprocessed anatomical and functional data, with confound tables and reports.", "derivatives"),
    (f"{_FP}/{_S}", "Preprocessed data for one participant, one folder per session.", "derivatives"),
    (f"{_FP}/{_SS}/func", "Preprocessed BOLD in each output space, with brain masks and confound tables.", "derivatives"),
    (f"{_FP}/({_S}|{_SS})/anat", "Preprocessed anatomy: the T1w image in each space, tissue segmentations, surfaces, and transforms between spaces.", "derivatives"),
    (f"{_FP}/{_SS}/fmap", "Estimated field maps, used to correct distortion in the BOLD runs.", "derivatives"),
    (f"{_FP}/{_S}/figures", "The pictures used by this participant's fMRIPrep reports.", "derivatives"),
    (f"{_FP}/{_S}/log(/.*)?", "fMRIPrep's settings for each time it ran.", "derivatives"),
    (f"{_FP}/logs", "The citations and methods text fMRIPrep writes for papers.", "derivatives"),
    (f"{_FP}/sourcedata", "Inputs fMRIPrep made for itself: the FreeSurfer reconstructions.", "derivatives"),
    (f"{_FP}/sourcedata/freesurfer", "FreeSurfer reconstructions, one folder per participant, plus FreeSurfer's template brains.", "derivatives"),
    (f"{_FP}/sourcedata/freesurfer/{_S}", "This participant's FreeSurfer reconstruction.", "derivatives"),
    (f"{_FP}/sourcedata/freesurfer/fsaverage\\d*", "FreeSurfer's template brain, not a participant.", "derivatives"),
    (f"{_FP}/sourcedata/freesurfer/[^/]+/surf", "Cortical surface meshes and the measures on them. lh is the left hemisphere, rh the right.", "derivatives"),
    (f"{_FP}/sourcedata/freesurfer/[^/]+/mri", "FreeSurfer's volumes: the intensity-normalized brain and its segmentations.", "derivatives"),
    (f"{_FP}/sourcedata/freesurfer/[^/]+/label", "Cortical parcellations and labels. lh is the left hemisphere, rh the right.", "derivatives"),
    (f"{_FP}/sourcedata/freesurfer/[^/]+/stats", "FreeSurfer's tables of region sizes and cortical thickness.", "derivatives"),
    (f"{_FP}/sourcedata/freesurfer/[^/]+/mri/transforms(/.*)?", "FreeSurfer's transforms to its template space.", "derivatives"),
    (f"{_FP}/sourcedata/freesurfer/[^/]+/(scripts|touch)(/.*)?", "FreeSurfer's records of how it ran.", "derivatives"),

    (_GS, "Single-trial response estimates (GLMsingle) for the trial-based memory tasks.", "derivatives"),
    (f"{_GS}/{_S}", "Single-trial betas for one participant. Session folders hold the betas; the others describe each fit.", "derivatives"),
    (f"{_GS}/{_SS}/func", "Betas, one set of files per run. Volume i of a betas file is row i of its table.", "derivatives"),
    (f"{_GS}/{_S}/enc", "About the fit to all encoding runs: its trials, conditions, and settings.", "derivatives"),
    (f"{_GS}/{_S}/ret-image", "About the fit to image-cued retrieval runs: its trials, conditions, and settings.", "derivatives"),
    (f"{_GS}/{_S}/ret-word", "About the fit to word-cued retrieval runs: its trials, conditions, and settings.", "derivatives"),
    (f"{_GS}/{_S}/ret-(image|word)-tbonly", "About a retrieval fit without the session 30 runs. Its betas are not distributed.", "derivatives"),
    (f"{_GS}/{_S}/[^/]+/hrf", "The response function chosen at each voxel, and how well it fits.", "derivatives"),
    (f"{_GS}/{_S}/[^/]+/operator", "The ridge penalty at each voxel, and how much it mixes neighbouring trials.", "derivatives"),
    (f"{_GS}/{_S}/[^/]+/glmsingle_figures", "GLMsingle's diagnostic figures.", "derivatives"),

    (r"derivatives/nilearn_glm", "Condition contrast maps from first-level models.", "derivatives"),
    (f"derivatives/nilearn_glm/{_S}", "Contrast maps for one participant. func pools sessions; session folders hold single-session models.", "derivatives"),
    (f"derivatives/nilearn_glm/{_S}/func", "Contrast maps from models that pool this participant's sessions.", "derivatives"),
    (f"derivatives/nilearn_glm/{_SS}/func", "Contrast maps from models of this session alone.", "derivatives"),

    (r"derivatives/prf", "Population receptive field maps.", "derivatives"),
    (f"derivatives/prf/{_S}", "Population receptive field maps for one participant: preferred angle, eccentricity, size, and fit.", "derivatives"),

    (_SF, "Computed features of every image, word, and film.", "stimuli_features"),
    (f"{_SF}/shared1000", "Computed features of the 1,000 images, one table per model.", "stimuli_features"),
    (f"{_SF}/twp1000", "Computed features of the 1,000 words as text, one table per model.", "stimuli_features"),
    (f"{_SF}/twp1000/word_audio(/{_VOICE})?", "Computed features of the spoken words.", "stimuli_features"),
    (f"{_SF}/movies", "Computed features of the films, one folder per film.", "stimuli_features"),
    (f"{_SF}/(movies|shared1000|twp1000|psytwill/_archive)/psytwill_space_[^/]+", "A joint embedding of this stimulus set's features, with its version number.", "stimuli_features"),
    (f"{_SF}/movies/[^/]+", "Computed features of this film over time, one table per model.", "stimuli_features"),
    (f"{_SF}/movies/[^/]+/frames", "Still frames of this film, two per second. Names give the time in seconds.", "stimuli_features"),
    (f"{_SF}/movie_cues", "Computed features of the film recall cues, one table per model.", "stimuli_features"),
    (f"{_SF}/psytwill", "The feature tables gathered into one Parquet file per stimulus set and model group.", "stimuli_features"),
    (f"{_SF}/tb", "Item features placed on the time course of each trial-based run.", "stimuli_features"),
    (f"{_SF}/nat", "Film features placed on the time course of each film-viewing run.", "stimuli_features"),
    (f"{_SF}/(tb|nat)/{_S}", "Feature time courses for one participant's runs, one folder per session.", "stimuli_features"),
    (f"{_SF}/(tb|nat)/{_SS}", "Feature time courses for this session, one folder per run.", "stimuli_features"),
    (f"{_SF}/(tb|nat)/{_SS}/[^/]+(/features)?", "Feature time courses for one run, every half second from its first volume.", "stimuli_features"),
    (f"{_SF}/tb/{_SS}/[^/]+/movies", "This run's stimuli as a timeline.", "stimuli_features"),
    (f"{_SF}/tb/{_SS}/[^/]+/movies/[^/]+", "What was shown and said during this run, as the timeline viewer reads it.", "stimuli_features"),
    (f"{_SF}/tb/{_SS}/[^/]+/movies/[^/]+/frames", "What was on the screen during this run, two frames per second.", "stimuli_features"),
    (f"{_SF}/psytwill/_archive", "Feature tables from an earlier version.", "stimuli_features"),
    (f"{_SF}/_labels", "How stimuli were used in the study. Joins to the features on stimulus_id.", "stimuli_features"),
    (f"{_SF}/_inputs(/_batch)?", "The text given to the language models: words, captions, and transcripts.", "stimuli_features"),
    (f"{_SF}/figures(/stimulus_space)?", "Diagnostic figures of the joint feature space.", "stimuli_features"),
]
_COMPILED = [(re.compile(p), text, doc) for p, text, doc in DESCRIBE]


def describe(rel):
    """(one line, docs page name) for a path below the dataset root ("." for
    the root itself), or ("", None)."""
    for pat, text, doc in _COMPILED:
        if pat.fullmatch(rel):
            return text, doc
    return "", None
