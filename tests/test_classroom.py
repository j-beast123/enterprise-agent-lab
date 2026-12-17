"""노트북에 보이는 핵심 정책이 실제 기억 구축에 적용되는지 검증한다."""
from memory_lab import classroom
from test_memory_lab import ScriptedLLM, source, facts, ops


def test_fifo_policy_hook_controls_eviction_and_records_removed_chunks():
    class SmallFIFO(classroom.ObservedFIFO):
        calls = 0

        def trim_oldest(self):
            self.calls += 1
            while self.stored_tokens() > self.budget:
                self.entries.pop(0)

    model = ScriptedLLM([])
    memory = SmallFIFO(model, 256)
    memory.ingest([source(str(i), 'business record ' * 90) for i in range(4)])
    assert memory.calls > 0
    assert memory.stored_tokens() <= 256
    assert memory.evictions
    assert not model.calls  # FIFO 구축은 모델 추론을 사용하지 않는다.


def test_mem0_notebook_hook_keeps_updates_and_duplicate_protection():
    class NotebookMemory(classroom.FactMemory):
        processed = 0

        def _process_part(self, record, original):
            self.processed += 1
            extracted = self.extract_facts(record)
            self.update_facts(extracted, original)

    model = ScriptedLLM([facts('Count is 6.'), facts('Count is 7.'), ops('UPDATE', 'm1')])
    memory = NotebookMemory(model, classroom.JsonClient(model), 'Keep facts.', 'Preserve corrections.', '관련도 우선')
    records = [source('a', 'Original.'), source('b', 'Correction.')]
    memory.ingest(records)
    memory.ingest(records)
    assert memory.processed == 2
    assert [h['op'] for h in memory.history] == ['ADD', 'UPDATE']
    assert memory.entries[0]['text'] == 'Count is 7.'
    assert not memory.failures
