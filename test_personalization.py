import os, tempfile
from datetime import datetime, timedelta, timezone
fd, path = tempfile.mkstemp(prefix='domivko_test_', suffix='.sqlite')
os.close(fd)
os.environ['DATABASE_URL'] = 'sqlite:///' + path
try:
    import database
    from database import Speaker, Command, Room, Device, SessionLocal
    database.init_db()
    with SessionLocal() as db:
        user1=Speaker(name='liliia',is_guest=False,role='user')
        user2=Speaker(name='oleh',is_guest=False,role='user')
        guest=Speaker(name='Гість',is_guest=True,role='guest')
        db.add_all([user1,user2,guest]);db.flush()
        room=db.query(Room).filter(Room.name=='Спальня').one()
        light=db.query(Device).filter(Device.room_id==room.id,Device.name=='Світло').one()
        base=datetime(2026,8,31,7,0)
        for i in range(35):
            dt=base+timedelta(days=i)
            db.add(Command(speaker_id=user1.id,room_id=room.id,device_id=light.id,
                raw_text='Увімкни світло',intent='Увімкнення світла',requested_action='on',
                execution_status='synthetic', initiated_by='synthetic_behavior_generator',
                trigger_type='synthetic',classification_source='synthetic',created_at=dt))
        for i in range(5):
            dt=base+timedelta(days=i)
            db.add(Command(speaker_id=user2.id,room_id=room.id,device_id=light.id,
                raw_text='Вимкни світло',intent='Вимкнення світла',requested_action='off',
                execution_status='executed', initiated_by='user',
                trigger_type='wake_word',classification_source='rules', created_at=dt))
        db.commit()
    from personalization_service import registered_users,load_profile,recommendation_key
    from decision_engine import submit_feedback
    users=registered_users()
    print('users:',[u.name for u in users]); assert len(users)==2
    liliia=next(x for x in users if x.name=='liliia')
    profile=load_profile(liliia)
    print('snapshot:', profile.mode,profile.total_commands,len(profile.patterns),len(profile.predictions),len(profile.decisions))
    assert profile.mode=='demo'
    assert profile.total_commands==35
    assert profile.decisions, 'Expected synthetic-only forecast to produce demo recommendation'
    decision=profile.decisions[0]
    print('decision:',decision.kind,decision.probability)
    assert submit_feedback(decision,True,speaker_id=liliia.id)
    assert not submit_feedback(decision,False,speaker_id=liliia.id)
    profile2=load_profile(liliia)
    print('feedback:',profile2.feedback_today)
    assert profile2.feedback_today[recommendation_key(decision)] is True
    o=next(x for x in users if x.name=='oleh')
    p2=load_profile(o)
    print('real snapshot:',p2.mode,p2.total_commands,len(p2.patterns),len(p2.decisions))
    assert p2.mode=='real' and p2.total_commands==5
    from sqlalchemy import select,func
    with SessionLocal() as db:
        count=db.scalar(select(func.count(database.Prediction.id)))
        evt_count=db.scalar(select(func.count(database.LearningEvent.id)))
        assert count==1 and evt_count==1
        print('persisted:',count,evt_count)
    print('ALL SERVICE TESTS PASSED')
finally:
    if "database" in globals():
        database.engine.dispose()
    os.unlink(path)
