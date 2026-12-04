# ----------------------------
# Column mapping (WEIMS items)
# ----------------------------
# WEIMS subscales, 3 items each.
# The column names here are matched by exact string equality.
WEIMS_COLUMNS = {
    "IDEN": [
        "Because this is the type of work I chose to do to attain a certain lifestyle.",
        "Because I chose this type of work to attain my career goals.",
        "Because it is the type of work I have chosen to attain certain important objectives.",
    ],
    "EXT": [
        "For the income it provides me.",
        "Because it allows me to earn money.",
        "Because this type of work provides me with security.",
    ],
    "AMO": [
        "I ask myself this question, I don’t seem to be able to manage the important tasks related to this work.",
        "I don’t know why, we are provided with unrealistic working conditions.",
        "I don’t know, too much is expected of us.",
    ],
    "IM": [
        "Because I derive much pleasure from learning new things.",
        "For the satisfaction I experience from taking on interesting challenges.",
        "For the satisfaction I experience when I am successful at doing difficult tasks.",
    ],
    "INTEG": [
        "Because it has become a fundamental part of who I am.",
        "Because it is part of the way in which I have chosen to live my life.",
        "Because this job is a part of my life.",
    ],
    "INTRO": [
        "Because I want to succeed at this job, if not I would be very ashamed of myself.",
        "Because I want to be very good at this work, otherwise I would be very disappointed.",
        "Because I want to be a “winner” in life.",
    ],
}

JOB_ENJOYMENT_COL = "Do you enjoy your job?"

# Demographics used in paper figures
GENDER_COL = "What is your gender?"
BIRTHYEAR_COL = "What year were you born?"
CURRENT_LOC_COL = "Where are you currently located?"
