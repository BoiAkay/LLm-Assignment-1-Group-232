**Sample 1** (aws_03, pages 15-16, grounding overlap 0.783)

Instruction: I'm trying to set up a Client VPN endpoint but I'm not sure how to choose the right CIDR block size. Can you help?

Response:
1. Determine the maximum number of concurrent connections you plan to support.
2. Calculate the required number of IP addresses by doubling the maximum number of concurrent connections.
3. Assign a CIDR block that contains the calculated number of IP addresses.
4. Ensure the client CIDR range cannot be changed after creating the Client VPN endpoint.

---
**Sample 2** (aws_01, pages 152-157, grounding overlap 0.783)

Instruction: How do I refresh Trusted Advisor checks for multiple accounts?

Response:
1. Sign in to the management account of the organization.
2. Navigate to the AWS Trusted Advisor console at https://console.aws.amazon.com/trustedadvisor/.
3. Choose the Refresh all checks button located on the Trusted Advisor Recommendations page.
4. Confirm the action by clicking Yes to refresh all checks across all accounts.

---
**Sample 3** (aws_04, pages 1414-1417, grounding overlap 1.0)

Instruction: I want to know how to check if my instances are running in an interruptible Capacity Reservation.

Response:
1. Open the Amazon EC2 console at https://console.aws.amazon.com/ec2/.
2. Choose Capacity Reservations.
3. In the Interruptible column, look for reservations marked Yes.
4. Note the reservation IDs for use in your instance launches.

---
**Sample 4** (aws_04, pages 980-982, grounding overlap 0.611)

Instruction: Can you guide me on how to increase the number of active vCPUs from 8 to 16 on an m6i.4xlarge instance?

Response:
1. Open a PowerShell window.
2. Type `Edit-EC2InstanceCpuOption -InstanceId 'i-1234567890abcdef0' -CoreCount 8 -ThreadsPerCore 2` and press Enter.
3. Wait for the operation to complete.
4. Verify the change by running `Edit-EC2InstanceCpuOption -InstanceId 'i-1234567890abcdef0'`.

---
**Sample 5** (aws_04, pages 432-435, grounding overlap 0.714)

Instruction: How can I check the CPU credits usage for a specific instance?

Response:
1. Open the Amazon EC2 console at https://console.aws.amazon.com/ec2/.
2. In the navigation pane, choose Instances.
3. Select the instance you want to monitor.
4. Under the instance details, click on the Metrics tab.
5. Choose CPU Credits from the list of metrics.
6. View the CPU credits usage graph and metrics.
