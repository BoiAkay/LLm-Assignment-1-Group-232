"""Answer key for the B3 rule rater and the LLM judge: the key points a good answer to p01-p03 contains.

Built from the guides in data/domain_corpus; `evidence` quotes the wording found there. A point is covered when ANY of its patterns matches the
answer; a term counts when the answer uses it (terms the question already contains are ignored). The Ubuntu Server Guide has no dedicated SSH
troubleshooting chapter, so the p01 points are assembled from its OpenSSH, ufw and systemd text. Edit this file if the team disagrees, and add an
entry here when prompts.json gets a new core prompt.
"""

KEY = {
    "p01": {
        "points": [
            {"point": "check that the SSH server is installed and running, and restart it",
             "patterns": [r"systemctl\s+(?:status|is-active|start|restart|enable)\s+ssh", r"openssh-server", r"service\s+ssh"],
             "evidence": "ubuntu_01: 'sudo systemctl restart ssh.service'; 'installing openssh-server'"},
            {"point": "check that the firewall allows port 22",
             "patterns": [r"\bufw\b", r"\bfirewall\b", r"\biptables\b"],
             "evidence": "ubuntu_01: 'To open a port (SSH in this example): sudo ufw allow 22'; 'sudo ufw status'"},
            {"point": "check the port sshd listens on (configuration and open sockets)",
             "patterns": [r"sshd_config", r"\bPort\s+\d+", r"\bss\s+-", r"\bnetstat\b", r"\blisten(?:s|ing)?\b"],
             "evidence": "ubuntu_01: '/etc/ssh/sshd_config'; 'sudo ss -tap' lists the sockets"},
            {"point": "read the SSH logs",
             "patterns": [r"journalctl", r"auth\.log", r"/var/log/"],
             "evidence": "ubuntu_01: 'journalctl -u ...'; '/var/log/auth.log'"},
            {"point": "retry the connection with verbose client output",
             "patterns": [r"\bssh\s+-v", r"\bverbose\b", r"test the connection", r"connect(?:ing)? again"],
             "evidence": "ubuntu_01: 'ssh -v <server> exit'"}],
        "terms": ["sshd", "systemctl", "ufw", "sshd_config", "journalctl", "auth.log", "ss -", "netstat"]},
    "p02": {
        "points": [
            {"point": "tell system status checks (AWS hardware) from instance status checks (the instance itself)",
             "patterns": [r"system status", r"instance status"],
             "evidence": "aws_04: 'System status checks automatically monitor the AWS infrastructure on which your EC2 instance runs'"},
            {"point": "reboot the instance after a failed instance status check",
             "patterns": [r"\breboot"],
             "evidence": "aws_04: 'If an instance status check fails, you can reboot the instance and retrieve the system logs'"},
            {"point": "stop and start the instance when the system status check keeps failing",
             "patterns": [r"stop(?:\s+and|\s+then|/)\s*(?:then\s+)?start", r"stop the instance", r"stopping and starting"],
             "evidence": "aws_04: 'If a system status check continues to fail, we recommend that you manually stop and start the instance'"},
            {"point": "read the system log, console output or screenshot of the unreachable instance",
             "patterns": [r"system log", r"console output", r"get-console-output", r"screenshot", r"serial console"],
             "evidence": "aws_04: 'Actions, Monitor and troubleshoot, Get system log'; 'aws ec2 get-console-output'"},
            {"point": "check the status checks in the console or with the CLI",
             "patterns": [r"describe-instance-status", r"status checks? tab", r"monitor and troubleshoot"],
             "evidence": "aws_04: 'aws ec2 describe-instance-status'"},
            {"point": "use a recovery tool or an automatic recovery alarm",
             "patterns": [r"ec2rescue", r"\brecover", r"cloudwatch"],
             "evidence": "aws_04: 'Troubleshoot impaired Amazon EC2 Linux instance using EC2Rescue'; 'simplified automatic recovery'"}],
        "terms": ["system status", "instance status", "describe-instance-status", "get-console-output", "ec2rescue", "system log", "console output",
                  "monitor and troubleshoot", "stop and start"]},
    "p03": {
        "points": [
            {"point": "check that a target network (subnet) is associated with the endpoint",
             "patterns": [r"target network", r"associat\w+ (?:a |the )?(?:target|subnet)"],
             "evidence": "aws_03: 'A target network is the network that you associate with a Client VPN endpoint'"},
            {"point": "check the authorization rules for the user group and the destination CIDR",
             "patterns": [r"authorization rule"],
             "evidence": "aws_03: 'An authorization rule restricts the users who can access a network'"},
            {"point": "check the endpoint route table for a route to the destination",
             "patterns": [r"route table", r"\broutes?\b"],
             "evidence": "aws_03: 'Each Client VPN endpoint has a route table that describes the available destination network routes'"},
            {"point": "check the security groups on the endpoint and on the target resources",
             "patterns": [r"security group"],
             "evidence": "aws_03: 'security group-based access control'"},
            {"point": "check the authentication, client certificate and client configuration file",
             "patterns": [r"certificate", r"authenticat", r"\.ovpn", r"client configuration"],
             "evidence": "aws_03: 'Mutual authentication'; 'add the client certificate and the client private key to the .ovpn configuration file'"},
            {"point": "use connection logs, check DNS and client CIDR overlap",
             "patterns": [r"connection log", r"cloudwatch", r"\bdns\b", r"overlap", r"\bcidr\b"],
             "evidence": "aws_03: 'connection logs'; 'Client CIDR ranges cannot overlap with the local CIDR of the VPC'"}],
        "terms": ["security group", "certificate", "client cidr", "connection log", "cloudwatch", "dns", ".ovpn", "mutual authentication", "overlap"]},
}
