"""Create the four domain tables for the initial service snapshot."""

from alembic import op
import sqlalchemy as sa

revision = "0002"
down_revision = "0001"


def upgrade() -> None:
    op.create_table(
        'accounts',
        sa.Column('tenant_id', sa.String(), nullable=False),
        sa.Column('name', sa.String(), nullable=False),
        sa.Column('plan', sa.String(), nullable=False),
        sa.Column('region', sa.String(), nullable=False),
        sa.Column('storage_used_gib', sa.Integer(), nullable=False),
        sa.Column('storage_limit_gib', sa.Integer(), nullable=False),
        sa.CheckConstraint('storage_limit_gib >= 0', name='nonnegative_limit'),
        sa.CheckConstraint('storage_used_gib >= 0', name='nonnegative_usage'),
        sa.PrimaryKeyConstraint('tenant_id'),
        schema='domain',
    )
    op.create_table(
        'service_statuses',
        sa.Column('service_id', sa.String(), nullable=False),
        sa.Column('region', sa.String(), nullable=False),
        sa.Column('status', sa.String(), nullable=False),
        sa.Column('incident_id', sa.String(), nullable=True),
        sa.Column('description', sa.String(), nullable=False),
        sa.CheckConstraint("status IN ('operational', 'degraded', 'outage')", name='valid_service_status'),
        sa.PrimaryKeyConstraint('service_id', 'region'),
        schema='domain',
    )
    op.create_table(
        'identities',
        sa.Column('user_id', sa.String(), nullable=False),
        sa.Column('tenant_id', sa.String(), nullable=False),
        sa.Column('role', sa.String(), nullable=False),
        sa.CheckConstraint("role IN ('user', 'operator')", name='valid_role'),
        sa.ForeignKeyConstraint(['tenant_id'], ['domain.accounts.tenant_id']),
        sa.PrimaryKeyConstraint('user_id'),
        sa.UniqueConstraint('user_id', 'tenant_id', name='identity_owner'),
        schema='domain',
    )
    op.create_table(
        'tickets',
        sa.Column('ticket_id', sa.String(), nullable=False),
        sa.Column('user_id', sa.String(), nullable=False),
        sa.Column('tenant_id', sa.String(), nullable=False),
        sa.Column('service_id', sa.String(), nullable=False),
        sa.Column('subject', sa.String(), nullable=False),
        sa.Column('description', sa.String(), nullable=False),
        sa.Column('priority', sa.String(), nullable=False),
        sa.Column('status', sa.String(), nullable=False),
        sa.CheckConstraint("priority IN ('P1', 'P2', 'P3')", name='valid_priority'),
        sa.ForeignKeyConstraint(
            ['user_id', 'tenant_id'],
            ['domain.identities.user_id', 'domain.identities.tenant_id'],
            name='ticket_owner',
        ),
        sa.PrimaryKeyConstraint('ticket_id'),
        schema='domain',
    )


def downgrade() -> None:
    op.drop_table('tickets', schema='domain')
    op.drop_table('identities', schema='domain')
    op.drop_table('service_statuses', schema='domain')
    op.drop_table('accounts', schema='domain')
