


def update_answer(answer_type, cop, answer_correctness):
    
    if answer_type == cop:
        best_em = 1.0
        answer_correctness.append(1)
    elif answer_type == 7:
        best_em = 7.0
    else:
        best_em = 0.0
        answer_correctness.append(0)
    return best_em


def final_evaluate(answer_correctness):
    
    return {
        'result num': len(answer_correctness),
        'accuracy': sum(answer_correctness) / len(answer_correctness),
    }
